"""M1-58: one version of each format. A file in an older one is refused, with the next step, through every way in."""
from __future__ import annotations

import hashlib
import inspect
import json
import shutil
from pathlib import Path

import pytest

import greenware
from greenware.bundle.glb import write_glb
from greenware.bundle.ids import canonical_json, fingerprint, normalise_text
from greenware.bundle.read import open_bundle, read_bundle
from greenware.ops.build import build_bundle
from greenware.ops.table import load_all
from greenware.run.recipe import _recipe_id
from helpers.three_ways import sdk, three_ways

BOX = "programs/box.gw.py"
REBUILD = "rebuild the bundle from its program"
VIEW = {"eye": [1, -2, 1], "target": [0, 0, 0.1]}
# What each operation that reads a bundle needs beside it.
READERS = {"sheet": {}, "picture": {"views": [VIEW]}, "measure": {}, "check": {}, "matrix": {"engines": ["three"]},
           "roblox": {}}


def test_every_operation_that_reads_a_bundle_is_listed():
    """A new operation that takes a bundle is held to the refusals below. `update` first needs a saved scene."""
    takes = {name for name, op in load_all().items() if "bundle" in inspect.signature(op.fn).parameters}
    assert takes == set(READERS) | {"update"}


def _published(workspace, *, side=None, files=None, inventory=True) -> Path:
    """A box's bundle in out/older, as an older Greenware would have published it: `side` edits its sidecar and
    `files` its other files, and its GLB and its file inventory follow."""
    _, _, built = build_bundle(BOX)
    side = {**built["sidecar"], **(side or {})}
    side = {k: v for k, v in side.items() if v is not None}
    raw = json.dumps(side).encode()
    pointer = {"sidecar": "box.gw.json", "sha256": hashlib.sha256(raw).hexdigest()}
    held = {name: data for name, data in built["files"].items() if not name.endswith((".files.json", ".recipe.json"))}
    held |= {"box.gw.json": raw, "box.glb": write_glb("box", built["glb_levels"][0], {"greenware": pointer}),
             "box.recipe.json": built["files"]["box.recipe.json"], **(files or {})}
    if inventory:
        held["box.files.json"] = json.dumps({"greenware": "files-1", "asset": "box", "files": {
            name: hashlib.sha256(data).hexdigest() for name, data in held.items()}}).encode()
    folder = workspace / "out" / "older"
    folder.mkdir(parents=True)
    for name, data in held.items():
        (folder / name).write_bytes(data)
    return folder


def _refused(error, said):
    assert error["code"] == "BAD_BUNDLE" and said in error["message"] and error["next"] == REBUILD, error


def _rebuilds(folder):
    """The step, followed: the bundle's own program builds a bundle every reader reads."""
    program = folder.parent / "again" / "box.gw.py"
    program.parent.mkdir()
    shutil.copyfile(folder / "box.gw.py", program)
    built = sdk("build", program=str(program), out=str(folder.parent / "again"))
    assert sdk("check", bundle=built["bundle"])["ok"]


def _without_inventory(workspace):
    return _published(workspace, side={"files": None, "recipe": None, "output_id": None}, inventory=False)


def _parts_1(workspace):
    record = {**build_bundle(BOX)[0].model_dump(mode="json", exclude_none=True), "greenware": "parts-1"}
    return _published(workspace, files={"box.parts.json": json.dumps(record).encode()})


def _source_1(workspace):
    text = (workspace / BOX).read_text(encoding="utf-8")
    recipe = json.loads(build_bundle(BOX)[2]["files"]["box.recipe.json"])
    older = hashlib.sha256(b"greenware-source-1\0" + normalise_text(text).encode() + b"\0"
                           + canonical_json(recipe["params"])).hexdigest()
    assert older != recipe["source"]
    recipe |= {"source": older}
    recipe |= {"id": _recipe_id(recipe)}
    return _published(workspace, side={"source": older}, files={"box.recipe.json": json.dumps(recipe).encode()})


OLDER_BUNDLES = {"no inventory": (_without_inventory, "has no file inventory"),
                 "parts-1": (_parts_1, "the parts record is in the format parts-1, and this Greenware reads parts-2"),
                 "source-1": (_source_1, "an older Greenware wrote the bundle")}


@pytest.mark.parametrize("form", OLDER_BUNDLES)
@pytest.mark.parametrize("op", READERS)
def test_an_older_bundle_is_refused_by_every_reader(workspace, form, op):
    make, said = OLDER_BUNDLES[form]
    folder = make(workspace)
    before = sorted(p.name for p in folder.iterdir())
    answer = three_ways(op, bundle=str(folder), **READERS[op])
    _refused(answer["error"], said)
    assert sorted(p.name for p in folder.iterdir()) == before


@pytest.mark.parametrize("form", OLDER_BUNDLES)
def test_the_step_for_an_older_bundle_works(workspace, form):
    _rebuilds(OLDER_BUNDLES[form][0](workspace))


@pytest.mark.parametrize("form", OLDER_BUNDLES)
def test_the_original_of_a_placed_copy_is_still_read(workspace, form):
    """A scene saved with an older bundle must still update, so `update` may read that bundle as its original."""
    folder = OLDER_BUNDLES[form][0](workspace)
    with open_bundle(folder, older=True) as original:
        assert original.asset == "box"
    from greenware.ops.update import _snapshot_original

    _snapshot_original(folder, workspace / "copy")
    assert (workspace / "copy" / "box.glb").read_bytes() == (folder / "box.glb").read_bytes()


def test_an_older_fingerprint_is_refused(workspace):
    sdk("build", program=BOX, pictures=False)  # check runs a program only once it has been built here
    older = "7b21c7d5695943236961442d00b955cc63482872a1df5c99d468d244dfd9bbb3"  # the box's, in the first form
    folder = _published(workspace, side={"fingerprint": older})
    read_bundle(folder)
    _refused(three_ways("check", bundle=str(folder))["error"], "the recorded fingerprint is not the one")
    _rebuilds(folder)


def test_an_older_revision_is_refused(workspace):
    (workspace / ".greenware").mkdir()  # a workspace, as init makes one: revisions are kept only there
    (workspace / ".greenware" / "workspace.json").write_text('{"greenware": "workspace-1", "name": "t"}\n',
                                                             encoding="utf-8")
    built = sdk("build", program=BOX)
    kept = workspace / ".greenware" / "revisions"
    text = (workspace / BOX).read_text(encoding="utf-8")
    params = json.loads((kept / built["source"] / "revision.json").read_text(encoding="utf-8"))["params"]
    older = hashlib.sha256(b"greenware-source-1\0" + normalise_text(text).encode() + b"\0"
                           + canonical_json(params)).hexdigest()
    shutil.copytree(kept / built["source"], kept / older)
    error = three_ways("edit", program=BOX, base=older, replacements=[{"old": "0.4", "new": "0.5"}])["error"]
    assert error["code"] == "REVISION_DAMAGED" and "build the program again" in error["next"], error


def test_every_record_and_id_has_one_form(workspace):
    """A plain asset, one with a moving part, and one with bones: the same marks, whatever the asset holds."""
    for program in ("box", "cabinet", "figure"):
        record, _, built = build_bundle(f"programs/{program}.gw.py")
        assert record.greenware == "parts-2"
        tree, skin = built["glb_nodes"], built["glb_skin"]
        assert fingerprint(built["glb_levels"], built["sidecar"], nodes=tree, skin=skin) == built["sidecar"]["fingerprint"]


# The cameras file


@pytest.fixture
def cameras(workspace):
    bundle = sdk("build", program=BOX)["bundle"]
    drawn = sdk("picture", bundle=bundle, views=[VIEW], size=96, device="cpu", name="first")
    return bundle, Path(drawn["cameras"])


@pytest.mark.parametrize("form", ["cameras-1", "cameras-2"])
def test_an_older_cameras_file_is_refused(cameras, form):
    bundle, path = cameras
    saved = json.loads(path.read_text(encoding="utf-8"))
    saved["greenware"] = form
    if form == "cameras-1":
        del saved["layout"]
    path.write_text(json.dumps(saved), encoding="utf-8")
    error = three_ways("picture", bundle=bundle, cameras=str(path), device="cpu", name="again")["error"]
    assert error["code"] == "BAD_CAMERAS" and f"in the format {form}, and this Greenware reads cameras-3" in error["message"]
    assert "ask" in error["next"] and "views" in error["next"] and "leaving out any that are empty" in error["next"], error
    # The step, followed: each view's ask, given as views, writes a file this Greenware reads.
    layout = {k: v for k, v in (saved.get("layout") or {}).items() if k != "decorated" and v}
    drawn = greenware.picture(bundle, views=[view["ask"] for view in saved["views"]], size=96, device="cpu", name="new",
                              **layout)
    assert json.loads(Path(drawn.cameras).read_text(encoding="utf-8"))["greenware"] == "cameras-3"
    assert greenware.picture(bundle, cameras=drawn.cameras, device="cpu", name="new").views == drawn.views
