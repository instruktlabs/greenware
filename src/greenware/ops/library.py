"""Private, immutable collections of reviewed files. No program runs during save or fetch."""
from __future__ import annotations

import contextlib
import hashlib
import json
import os
from pathlib import Path
import re
import tempfile

from pydantic import BaseModel, ConfigDict

from greenware.bundle.storage import bad_bundle, bundle_session, file_inventory, path_lock, relative_file, retry_sharing
from greenware.errors import GreenwareError
from greenware.links import follows_link
from greenware.ops.paths import shown
from greenware.ops.table import operation

DEFAULT = ".greenware/collection"
_HEX = re.compile("[0-9a-f]{64}")


def _digest(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


class Review(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True)
    asset: str
    source: str
    fingerprint: str
    output_id: str
    bundle_generation: str
    authors: list[str]
    licence: str
    model: str
    harness: str
    note: str

    def bytes(self) -> bytes:
        return (json.dumps({"greenware": "review-1", **self.model_dump()}, sort_keys=True,
                           ensure_ascii=False, indent=2) + "\n").encode("utf8")


class Saved(Review):
    revision: str
    collection: str

    def text(self) -> str:
        return f"{self.asset}  {self.revision}\ncollection  {self.collection}/\nsource  {self.source}"


class Fetched(Saved):
    bundle: str

    def text(self) -> str:
        return f"{super().text()}\nbundle  {self.bundle}/"


def _path(value) -> Path:
    if not str(value).strip():
        raise GreenwareError("BAD_ARGUMENT", "An output folder is empty.", "Give a local folder name.")
    absolute = Path(os.path.abspath(Path(value).expanduser()))
    if follows_link(absolute):
        raise GreenwareError("BAD_ARGUMENT", "The output folder follows a filesystem link.",
                             "Use a local folder without links.")
    return absolute


def _apart(destination, source):
    if destination.is_relative_to(source) or source.is_relative_to(destination):
        raise GreenwareError("BAD_ARGUMENT", "The destination and source folders overlap.",
                             "Give separate folders outside one another.")


def _revision(root: Path, revision: str) -> Path:
    if not isinstance(revision, str) or not _HEX.fullmatch(revision):
        raise GreenwareError("BAD_ARGUMENT", "The revision must be the complete 64-character id.",
                             "Copy revision from the save result.")
    return relative_file(root, f"{revision[:2]}/{revision}")


def _text(field, value, *, empty=True):
    if not isinstance(value, str) or len(value) > 256 or (not empty and not value.strip()) or not value.isprintable():
        raise GreenwareError("BAD_ARGUMENT", f"The {field} is invalid.",
                             f"Give {field} as one line of text up to 256 characters.")
    return value.strip()


def _checked(found, authors, model, harness, licence, note) -> Review:
    side = found.sidecar
    latest = found.history[-1] if found.history else side
    original = latest.get("licence", "NOASSERTION")
    recorded = side.get("licence", "NOASSERTION")
    if original == "NOASSERTION":
        original = recorded
    elif recorded not in (original, "NOASSERTION"):
        raise bad_bundle("the recorded licence conflicts with the latest history")
    supplied = _text("licence", original if licence is None else licence, empty=False)
    if original not in (supplied, "NOASSERTION"):
        raise GreenwareError("BAD_ARGUMENT", "The licence would replace one already on the asset.",
                             "Leave licence out to keep the supplied credit.")
    credits = side.get("authors", [])
    if not isinstance(credits, list) or not all(isinstance(a, str) for a in credits):
        raise bad_bundle("the asset's authors are not a list of names")
    credits = list(dict.fromkeys([*credits, *latest.get("authors", [])]))
    extra = list(authors) if authors is not None else []
    if len(credits) + len(extra) > 64:
        raise GreenwareError("BAD_ARGUMENT", "A review takes up to 64 author names.",
                             "Use the original credit and add only the new contributors.")
    names = [_text("author", value, empty=False) for value in [*credits, *extra]]
    for field in ("source", "fingerprint", "output_id"):
        if not isinstance(side.get(field), str) or not _HEX.fullmatch(side[field]):
            raise bad_bundle(f"the bundle does not give a valid {field}")
    return Review(asset=found.asset, source=side["source"], fingerprint=side["fingerprint"],
                  output_id=side["output_id"], bundle_generation=found.generation,
                  authors=list(dict.fromkeys(names)), licence=supplied, model=_text("model", model),
                  harness=_text("harness", harness), note=_text("note", note))


@contextlib.contextmanager
def _publication(bundle, *, runtime=False, recover=True):
    """Give collection operations the same verified view of an asset or a whole scene."""
    from greenware.bundle.read import open_bundle
    from greenware.ops import scene_ops

    folder = Path(bundle).expanduser()
    if scene := scene_ops.scene_of(folder):
        from greenware.ops.scene_collection import delivery

        with bundle_session(folder, recover=recover) as held:
            yield delivery(scene_ops._open(held, scene, runtime=runtime, recover=recover))
    else:
        with open_bundle(folder, runtime=runtime, recover=recover) as found:
            yield found


def _copy_members(found, dest: Path, *, omit=()) -> None:
    """Copy only declared members. Check every byte again as it crosses into the collection."""
    if hasattr(found, "opened"):
        from greenware.ops.scene_collection import copy_scene

        copy_scene(found, dest, omit=omit)
        return
    inventory = found.sidecar["files"]
    members, generation = file_inventory(found.path, inventory, found.asset)
    if generation != found.generation:
        raise bad_bundle("the inventory changed during the copy")
    _copy_files(found.path, dest, {**members, inventory: generation}, omit)


def _copy_files(folder, dest, members, omit):
    dest.mkdir(parents=True, exist_ok=True)
    for name, expected in members.items():
        if name in omit:
            continue
        source, target = relative_file(folder, name), relative_file(dest, name)
        target.parent.mkdir(parents=True, exist_ok=True)
        h = hashlib.sha256()
        with source.open("rb") as incoming, target.open("xb") as outgoing:
            for data in iter(lambda: incoming.read(1024 * 1024), b""):
                h.update(data)
                outgoing.write(data)
        if h.hexdigest() != expected:
            raise bad_bundle(f"{name} changed during the copy")


def _available(dest: Path) -> None:
    if os.path.lexists(dest):
        raise GreenwareError("DESTINATION_EXISTS", f"{dest.name} already exists.",
                             "Choose a new destination folder. Existing folders are never replaced.")


def _commit(stage: Path, dest: Path) -> None:
    _available(dest)
    retry_sharing(os.rename, stage, dest)


@contextlib.contextmanager
def _stage(dest: Path):
    """Prepare a complete copy on this volume, outside all destination locks."""
    dest.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix=".gw-copy-", dir=dest.parent, ignore_cleanup_errors=True) as tmp:
        stage = Path(tmp) / "complete"
        stage.mkdir()
        yield stage


@contextlib.contextmanager
def _new(dest: Path):
    """Check early, then check again under the lock, after releasing the source."""
    _available(dest)
    with _stage(dest) as stage:
        yield stage
        with bundle_session(dest, recover=False):
            _commit(stage, dest)


@contextlib.contextmanager
def _stored(root: Path, revision: str, *, recover=True):
    entry = _revision(root, revision)
    try:
        path = relative_file(entry, "review.json")
        if path.stat().st_size > 131072:
            raise ValueError
        raw = path.read_bytes()
        if _digest(raw) != revision:
            raise ValueError
        header = json.loads(raw)
        if header.pop("greenware") != "review-1":
            raise ValueError
        review = Review.model_validate(header)
        if not re.fullmatch("[A-Za-z][A-Za-z0-9_-]{0,63}", review.asset):
            raise ValueError
    except (OSError, ValueError, KeyError, AttributeError, TypeError):
        raise GreenwareError("BAD_REVISION", f"Revision {revision} is missing, incomplete or changed.",
                             "Check the collection and revision id, or recover that revision from a trusted copy.") from None
    with _publication(relative_file(entry, review.asset), recover=recover) as found:
        if (found.asset != review.asset or found.generation != review.bundle_generation
                or any(found.sidecar.get(k) != getattr(review, k) for k in ("source", "fingerprint", "output_id"))):
            raise bad_bundle("the stored files do not match the reviewed generation")
        yield review, found


@contextlib.contextmanager
def _writing():
    try:
        yield
    except (OSError, RuntimeError, UnicodeError) as exc:
        raise GreenwareError("COPY_FAILED", f"Could not finish the local copy ({type(exc).__name__}).",
                             "Check disk space, folder names and write access, then retry.") from None


@operation("save", collection=True)
def save(bundle: str, generation: str, *, collection: str = DEFAULT, authors: list[str] | None = None,
         model: str = "", harness: str = "", licence: str | None = None, note: str = "") -> Saved:
    """Save an exact reviewed bundle. Repeating the same save returns the same revision id.

    Args:
        bundle: the folder returned by build.
        generation: bundle_generation from the result you reviewed. A changed copy is refused. On the command line,
            `greenware build --json` and `greenware measure --bundle <folder> --json` print it.
        collection: private collection folder. Defaults to .greenware/collection here.
        authors: additional credited names. Existing credit stays.
        model: model used for the work, if any.
        harness: authoring harness, if any.
        licence: permission identifier supplied by the owner, when absent on the asset.
        note: short description of this revision.
    """
    with _writing(), contextlib.ExitStack() as stack:
        root = _path(collection)
        with _publication(bundle) as found:
            _apart(root, found.path)
            if found.generation != generation:
                raise GreenwareError("REVIEW_CHANGED", "This folder no longer holds the reviewed generation.",
                                     "Inspect the latest build and pass its bundle_generation as generation.")
            review = _checked(found, authors, model, harness, licence, note)
            raw = review.bytes()
            key = _digest(raw)
            dest = _revision(root, key)
            stage = None
            if not os.path.lexists(dest):
                stage = stack.enter_context(_stage(dest))
                _copy_members(found, stage / review.asset)
                (stage / "review.json").write_bytes(raw)
        with path_lock(dest, "collection"):
            if stage is not None and not os.path.lexists(dest):
                _commit(stage, dest)
            else:
                with _stored(root, key):
                    pass  # includes the full inventory check, even for retries
        return Saved(**review.model_dump(), revision=key, collection=shown(root))


@operation("fetch", collection=True)
def fetch(revision: str, out: str, *, collection: str = DEFAULT) -> Fetched:
    """Verify a saved revision and copy it into a fresh folder. No program is run or trusted.

    Args:
        revision: full id returned by save.
        out: a new folder for the bundle, outside the collection.
        collection: private folder used for save.
    """
    with _writing():
        root = _path(collection)
        dest = _path(out)
        _apart(dest, root)
        with _new(dest) as stage:
            with _stored(root, revision) as (review, found):
                _copy_members(found, stage)
        return Fetched(**review.model_dump(), revision=revision, collection=shown(root), bundle=shown(dest))
