"""Publish related bundle files together for cooperating local processes.

Build and matrix share a lock. A journal records old names before publication starts.
A failed or interrupted writer restores the old generation before the next reader runs.
The files keep their ordinary names for engine importers and plain GLB viewers.
"""
from __future__ import annotations

import contextlib
import errno
import hashlib
import json
import ntpath
import os
import time
from contextlib import contextmanager
from pathlib import Path, PureWindowsPath

from greenware.errors import GreenwareError
from greenware.links import follows_link
from greenware.scratch import scratch_directory


# Python 3.11 and 3.12 still use pathlib's pre-3.13 Windows device-name check.
def _reserved(name: str) -> bool:
    if hasattr(ntpath, "isreserved"):
        return ntpath.isreserved(name)
    return PureWindowsPath(name).is_reserved()


def bad_bundle(message: str) -> GreenwareError:
    return GreenwareError("BAD_BUNDLE", message, "rebuild the bundle from its program")


def relative_file(folder: Path, name: str) -> Path:
    """Only portable, unaliased files under this folder may be bundle members."""
    if not isinstance(name, str) or not name or "\\" in name or PureWindowsPath(name).drive:
        raise bad_bundle("a bundle member has an invalid filename")
    parts = name.split("/")
    if (parts[0].casefold() == "matrix" or any(
        s in ("", ".", "..") or s.endswith((".", " ")) or _reserved(s)
        or any(ord(c) < 32 or c in '<>:"|?*' for c in s) for s in parts
    )):
        raise bad_bundle("a bundle member has an invalid filename")
    root = folder.resolve()
    member = root.joinpath(*parts)
    if follows_link(member):
        raise bad_bundle("a bundle member follows a filesystem link")
    return member


def retry_sharing(operation, *args) -> None:
    """Retry short Windows sharing conflicts on an atomic filesystem operation."""
    for delay in (0.02, 0.05, 0.1, 0.25, 0.5):
        try:
            operation(*args)
            return
        except PermissionError as exc:
            if getattr(exc, "winerror", None) not in (5, 32, 33):
                raise
            time.sleep(delay)
    operation(*args)


def _replace(source: Path, destination: Path) -> None:
    retry_sharing(os.replace, source, destination)


def _journal(folder: Path) -> Path:
    return folder.parent / f".{folder.name}.greenware-publish"


def _ordered_dirs(names, *, deepest=False) -> list[str]:
    return sorted(names, key=lambda name: (name.count("/"), name), reverse=deepest)


def _parent_names(names) -> set[str]:
    directories = set()
    for name in names:
        while "/" in name:
            name = name.rsplit("/", 1)[0]
            directories.add(name)
    return directories


def _conflict(name: str, reason: str) -> GreenwareError:
    return GreenwareError("BUNDLE_FILE_CONFLICT", f"{name}: {reason}",
                          "preserve your edits or choose a fresh output directory")


def _publication_plan(folder: Path, files: dict[str, bytes], previous: dict[str, str], asset: str) -> dict:
    """Identify the actual old spellings, and prove any directory we must vacate is owned."""
    incoming_dirs = _parent_names(files)
    prior_dirs = _parent_names(previous)
    dir_names = incoming_dirs | prior_dirs
    if len({n.casefold() for n in dir_names}) != len(dir_names):
        raise _conflict(asset, "use one spelling for each directory across revisions")
    if {n.casefold() for n in files} & {n.casefold() for n in incoming_dirs}:
        raise _conflict(asset, "a new file also names a new directory")

    # Remember exact on-disk spelling even on Windows, where two spellings open the same file.
    listings = {}
    def existing(name):
        relative_file(folder, name)
        parent = folder
        for component in name.split("/"):
            if not parent.is_dir():
                return None
            if parent not in listings:
                entries = {}
                for entry in parent.iterdir():
                    entries.setdefault(entry.name.casefold(), []).append(entry)
                listings[parent] = entries
            matches = listings[parent].get(component.casefold(), [])
            if not matches:
                return None
            if len(matches) != 1:
                raise _conflict(name, "two existing names differ only in case")
            parent = matches[0]
            if parent.is_dir() and parent.name != component:
                raise _conflict(name, "the directory spelling differs from the existing directory")
        return parent

    by_case = {n.casefold(): n for n in previous}
    products = {f"{asset}{ext}" for ext in (".glb", ".files.json", ".gw.json", ".gw.py", ".parts.json", ".parts.bin", ".recipe.json")}
    def generated(name):
        if name == asset + ".history.json":
            from greenware.bundle.history import _local

            return bool(_local(folder, asset, repair=True))
        if name in ("sheet.png", "values.png", "wind.png"):
            # Recover the writer's own pictures when its inventory needs rebuilding.
            from PIL import Image
            try:
                with Image.open(folder / name) as image:
                    return image.info.get("Greenware") == f"look-1/{asset}/{name}"
            except (OSError, ValueError):
                return False
        prefix, _, tail = name.rpartition(".")
        return name in products or (tail == "glb" and prefix.startswith(asset + ".") and prefix[len(asset)+1:].isdigit())

    backup = set()
    remove_dirs = set()
    for name in sorted(set(files) | set(previous)):
        found = existing(name)
        if found is None:
            continue
        actual = found.relative_to(folder).as_posix()
        relative_file(folder, actual)
        if found.is_dir():
            if name not in files:
                continue
            # Only regular owned files and their known parent directories may give way to a file.
            pending = [found]
            while pending:
                directory = pending.pop()
                parent_name = directory.relative_to(folder).as_posix()
                if parent_name not in prior_dirs:
                    raise _conflict(parent_name, "the directory is outside the previous inventory")
                remove_dirs.add(parent_name)
                for child in directory.iterdir():
                    child_name = child.relative_to(folder).as_posix()
                    relative_file(folder, child_name)
                    if child.is_dir():
                        pending.append(child)
                    elif not child.is_file() or child_name not in previous:
                        raise _conflict(child_name, "the existing directory contains an unowned file")
            continue
        if not found.is_file():
            raise _conflict(actual, "the destination is not a regular file")
        old_name = by_case.get(actual.casefold())
        if old_name is None and (not generated(name) or actual != name):
            raise _conflict(actual, "the existing input is outside the previous inventory")
        if old_name is not None and old_name not in files and not generated(old_name):
            with found.open("rb") as f:
                if hashlib.file_digest(f, "sha256").hexdigest() != previous[old_name]:
                    raise _conflict(actual, "the obsolete input has local edits")
        backup.add(actual)

    create_dirs = set()
    for name in incoming_dirs:
        found = existing(name)
        if found is None:
            create_dirs.add(name)
        elif found.is_file():
            if found.relative_to(folder).as_posix() not in backup:
                raise _conflict(name, "an unowned file occupies a required directory")
            create_dirs.add(name)
    return {"schema": "publish-2", "backup": sorted(backup), "new": sorted(files),
            "create_dirs": _ordered_dirs(create_dirs), "remove_dirs": _ordered_dirs(remove_dirs, deepest=True)}


def _rollback(folder: Path, journal: Path) -> None:
    plan = json.loads((journal / "previous.json").read_bytes())
    if plan.get("schema") != "publish-2":
        _rollback_legacy(folder, journal, plan)
        return
    if (journal / "installing").is_file():
        # Moving files back to their staging slots makes recovery repeatable after another process death.
        for name in plan["new"]:
            staged = relative_file(journal / "new", name)
            target = relative_file(folder, name)
            if not staged.exists() and target.is_file():
                _replace(target, staged)
        for name in reversed(plan["create_dirs"]):
            directory = relative_file(folder, name)
            if directory.is_dir():
                directory.rmdir()
        for name in reversed(plan["remove_dirs"]):
            relative_file(folder, name).mkdir(exist_ok=True)
    for name in plan["backup"]:
        backup = relative_file(journal / "backup", name)
        if backup.is_file():
            _replace(backup, relative_file(folder, name))


def _rollback_legacy(folder: Path, journal: Path, existed: dict) -> None:
    # Version 1 moved each old file immediately before installing its replacement.
    # A deep new path may now occupy the directory where an old file must be restored.
    new_names = {name for name, present in existed.items() if not present}
    for name in new_names:
        target = relative_file(folder, name)
        if target.is_file():
            target.unlink()
    new_dirs = _parent_names(new_names)
    for name, present in existed.items():
        if not present:
            continue
        target = relative_file(folder, name)
        backup = relative_file(journal / "backup", name)
        if backup.is_file():
            if target.is_dir():
                blocking = {d for d in new_dirs if d == name or d.startswith(name + "/")}
                for directory in _ordered_dirs(blocking, deepest=True):
                    path = relative_file(folder, directory)
                    if path.is_dir():
                        path.rmdir()
            _replace(backup, target)


LOCK_WAIT_S = 7200
_POLL_S = 0.05


def _lock_folders(path: Path, kind: str):
    """Where the lock for a path may live, in order: its workspace, then the user's own folder. A workspace is the
    one place a sandboxed session is sure to be able to write; the user's folder serves every path outside one, and
    a workspace on a read-only volume."""
    from greenware.ops.revisions import workspace_of

    workspace = workspace_of(path)
    if workspace is not None:
        yield workspace / ".greenware" / "locks" / kind
    if kind == "built" and os.environ.get("GREENWARE_BUILT_LIST") and workspace is None:
        # An operator can mount the owner record outside received projects.
        # All clients using the same private record must share this lock.
        yield path.parent / "built-locks"
        return
    yield Path.home() / ".greenware" / f"{kind}-locks"


def _open(path: Path) -> int:
    """Open the lock's file, making its folder, which stays: removing it too would race with the next to lock."""
    path.parent.mkdir(parents=True, exist_ok=True)
    for left in range(40, -1, -1):
        try:
            return os.open(path, os.O_RDWR | os.O_CREAT, 0o600)
        except PermissionError:  # Windows: the last holder's file is on its way out
            if os.name != "nt" or not left:
                raise
            time.sleep(_POLL_S)


def _try_lock(fd: int) -> bool:
    """Take the OS's own lock on the open file, or say it is held. The OS lets go when the process ends."""
    try:
        if os.name == "nt":
            import msvcrt

            msvcrt.locking(fd, msvcrt.LK_NBLCK, 1)
        else:
            import fcntl

            fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
    except OSError as exc:
        if exc.errno in (errno.EACCES, errno.EAGAIN, errno.EDEADLK):
            return False
        raise
    return True


def _still_there(fd: int, path: Path) -> bool:
    """Whether the path still names the file that was locked. On Linux the last holder may have removed it while
    this process waited, and a lock on a file no one can open any more keeps no one out. Windows removes no open
    file."""
    if os.name == "nt":
        return True
    try:
        return os.path.samestat(os.fstat(fd), os.stat(path))
    except FileNotFoundError:
        return False


def _let_go(fd: int, path: Path) -> None:
    """Remove the lock's file and let go. Linux: remove while still holding, so no one can be let in to a file that
    is about to go. Windows: an open file cannot be removed, so whoever closes it last removes it."""
    if os.name != "nt":
        path.unlink(missing_ok=True)
    os.close(fd)
    if os.name == "nt":
        with contextlib.suppress(OSError):  # held by the next in line, which removes it in its turn
            path.unlink()


@contextmanager
def path_lock(path: Path, kind: str):
    """Serialize cooperating processes that operate on this resolved path.

    An OS lock on a small file, in the path's workspace or the user's own folder: never on the volume the path
    is on unless that is the workspace's, and never in TMPDIR. Process death releases the lock, and letting go
    removes the file.
    """
    path = path.expanduser().resolve()
    key = hashlib.sha256(os.fsencode(os.path.normcase(str(path)))).hexdigest()
    code = f"{kind.upper()}_LOCK_FAILED"
    lock = fd = None
    for folder in _lock_folders(path, kind):
        try:
            fd, lock = _open(folder / f"{key}.lock"), folder / f"{key}.lock"
            break
        except OSError:
            continue
    if fd is None:
        raise GreenwareError(code, f"could not open the {kind} lock",
                             "check access to the Greenware lock directory") from None
    until = time.monotonic() + LOCK_WAIT_S
    try:
        while True:
            if _try_lock(fd):
                if _still_there(fd, lock):
                    break
                os.close(fd)
                fd = None
                fd = _open(lock)
                continue
            if time.monotonic() > until:
                raise OSError
            time.sleep(_POLL_S)
    except BaseException as exc:  # also a Ctrl+C: never leave the file open, which would keep it from being removed
        if fd is not None:
            os.close(fd)
            if os.name == "nt":
                with contextlib.suppress(OSError):  # held by someone else, who removes it in turn
                    lock.unlink()
        if not isinstance(exc, OSError):
            raise
        raise GreenwareError(code, f"could not acquire the {kind} lock",
                             f"check for another operation using this {kind} and retry") from None
    try:
        yield path
    finally:
        _let_go(fd, lock)


@contextmanager
def bundle_session(folder: Path, *, recover: bool = True):
    """Hold the bundle lock from recovery and validation through the last native read."""
    with path_lock(folder, "bundle") as folder:
        journal = _journal(folder)
        if journal.exists():
            if not recover:
                raise GreenwareError("BUNDLE_RECOVERY_REQUIRED", "a previous build was interrupted",
                                     "read the bundle normally to restore it, then retry the diagnostic")
            if journal.is_symlink() or not (journal / "previous.json").is_file():
                raise bad_bundle("the publication journal is invalid")
            try:
                with scratch_directory(parent=folder.parent, prefix=".gw-recovery-", ignore_cleanup_errors=True) as tmp:
                    _rollback(folder, journal)
                    _replace(journal, Path(tmp) / "recovered")
            except (OSError, ValueError, AttributeError, TypeError):
                raise GreenwareError("BUNDLE_RECOVERY_FAILED", "could not restore the preceding generation",
                                     "close any file in use, check folder access and retry") from None
        yield folder


def publish(folder: Path, files: dict[str, bytes], previous: dict[str, str], asset: str) -> None:
    """Caller holds bundle_session. Collect all old files before changing directory shapes."""
    folder = folder.resolve()
    plan = _publication_plan(folder, files, previous, asset)
    folder.parent.mkdir(parents=True, exist_ok=True)
    with scratch_directory(parent=folder.parent, prefix=".gw-stage-", ignore_cleanup_errors=True) as scratch:
        work = Path(scratch)
        stage = work / "pending"
        (stage / "backup").mkdir(parents=True)
        for name, data in files.items():
            staged = relative_file(stage / "new", name)
            staged.parent.mkdir(parents=True, exist_ok=True)
            staged.write_bytes(data)
        (stage / "previous.json").write_text(json.dumps(plan), encoding="utf-8")
        folder.mkdir(exist_ok=True)
        journal = _journal(folder)
        _replace(stage, journal)
        try:
            for name in plan["backup"]:
                prior = relative_file(journal / "backup", name)
                prior.parent.mkdir(parents=True, exist_ok=True)
                _replace(relative_file(folder, name), prior)
            (journal / "installing").touch()
            for name in plan["remove_dirs"]:
                relative_file(folder, name).rmdir()
            for name in plan["create_dirs"]:
                relative_file(folder, name).mkdir()
            for name in plan["new"]:
                _replace(relative_file(journal / "new", name), relative_file(folder, name))
            _replace(journal, work / "retired")  # commit point
        except BaseException:
            _rollback(folder, journal)
            _replace(journal, work / "rolled-back")
            raise


def file_inventory(folder: Path, name: str, asset: str, *, inputs=None) -> tuple[dict[str, str], str]:
    """Read the exact-byte inventory. Its own digest identifies the published generation."""
    if name != f"{asset}.files.json":
        raise bad_bundle("the bundle file inventory has the wrong name")
    try:
        member = relative_file(folder, name)
        raw = inputs.read(member, index=True) if inputs else member.read_bytes()
        doc = json.loads(raw)
        files = doc["files"]
        if doc["greenware"] != "files-1" or doc["asset"] != asset or not isinstance(files, dict):
            raise ValueError
        if inputs:
            inputs.check_count(files)
        names = {n.casefold() for n in files}
        if len(names) != len(files) or name.casefold() in names:
            raise ValueError
        for filename, digest in files.items():
            relative_file(folder, filename)
            if not isinstance(digest, str) or len(digest) != 64 or any(c not in "0123456789abcdef" for c in digest):
                raise ValueError
    except (ValueError, KeyError, TypeError, OSError):
        raise bad_bundle("the bundle file inventory is missing or invalid") from None
    return files, hashlib.sha256(raw).hexdigest()
