"""The public issues and dogfood findings answered for 0.1.6. Everything here but the pictures is CPU-only."""
import pickle
import subprocess
import sys
import zlib
from concurrent.futures import ProcessPoolExecutor
from io import BytesIO
from pathlib import Path
from zipfile import ZipFile

import numpy as np
import pytest

import greenware as gw
from greenware import Asset, box, draw, drop, hinge, revolve, show_from, slide
from greenware.errors import DeviceLost, Fault, GreenwareError

RING = [(.4, 0), (.5, 0), (.5, .1), (.4, .1)]


def _fail(kind):
    from greenware.declare import BadDeclaration

    raise {"plain": lambda: GreenwareError("CODE", "message", "next step"),
           "device": lambda: DeviceLost("VIEW_FAILED", "lost", "try again"),
           "declared": lambda: BadDeclaration("lowest above highest"),
           "fault": lambda: Fault("a fault", "its step")}[kind]()


@pytest.mark.parametrize("kind", ("plain", "device", "declared", "fault"))
def test_an_error_crosses_a_process_pool_whole(kind):
    """Public issue 39. A pool pickles what its worker raised, and an error it cannot rebuild breaks the whole pool."""
    with pytest.raises((GreenwareError, Fault)) as here:
        _fail(kind)
    with ProcessPoolExecutor(1) as pool:
        with pytest.raises(type(here.value)) as there:
            pool.submit(_fail, kind).result(timeout=60)
        assert pool.submit(int, 3).result(timeout=60) == 3
    assert str(there.value) == str(here.value) and there.value.next == here.value.next
    assert getattr(there.value, "__notes__", []) == getattr(here.value, "__notes__", [])
    if kind != "fault":
        assert there.value.to_json() == here.value.to_json()
    again = pickle.loads(pickle.dumps(pickle.loads(pickle.dumps(here.value))))
    assert getattr(again, "__notes__", []) == getattr(here.value, "__notes__", [])


@pytest.mark.parametrize("steps", (1, 2, 3, 5, 8, 16))
@pytest.mark.parametrize("size,radius", (((1, 1, 1), .02), ((.6, .4, .05), .025), ((.2, .2, .2), .1)))
def test_box_steps_say_how_finely_the_edges_are_rounded(size, radius, steps):
    """Public issue 41."""
    mesh = draw(box(*size, radius=radius, steps=steps))
    p, tris = np.asarray(mesh.positions, float), np.asarray(mesh.indices).reshape(-1, 3)
    if size == (1, 1, 1):
        assert len(tris) == 12 + 24 * steps + 8 * steps ** 2
    assert np.allclose(p.max(0), np.array(size) / 2, atol=1e-6) and np.allclose(p.min(0), -np.array(size) / 2, atol=1e-6)
    # Closed, facing out: every edge is shared by two triangles that run it in opposite directions.
    _, where = np.unique(p.round(6), axis=0, return_inverse=True)
    t = where.reshape(-1)[tris]
    edges = np.concatenate([t[:, [0, 1]], t[:, [1, 2]], t[:, [2, 0]]])
    assert len(np.unique(edges, axis=0)) == len(edges)
    assert {tuple(e) for e in edges} == {tuple(e[::-1]) for e in edges}
    a, b, c = p[tris].swapaxes(0, 1)
    assert np.einsum("ij,ij->i", a, np.cross(b, c)).sum() / 6 > 0
    assert (np.linalg.norm(np.cross(b - a, c - a), axis=1) > 0).all()
    normals = np.asarray(mesh.normals, float)
    assert np.allclose(np.linalg.norm(normals, axis=1), 1, atol=1e-5)
    core = np.array(size) / 2 - radius
    assert np.allclose(np.linalg.norm(p - p.clip(-core, core), axis=1), radius, atol=1e-6)
    uv = np.asarray(mesh.uv0, float)
    assert uv.min() >= 0 and uv.max() <= 1


def test_box_steps_leave_the_plain_rounded_box_alone_and_coarsen_far_away():
    assert len(np.asarray(draw(box(1, 1, 1, radius=.02)).indices).reshape(-1, 3)) == 972
    counts = [len(np.asarray(draw(box(1, 1, 1, radius=.1, steps=8), level=k).indices).reshape(-1, 3)) for k in range(4)]
    assert counts == sorted(counts, reverse=True) and len(set(counts)) == 4


@pytest.mark.parametrize("given", ({"steps": 1}, {"radius": .02, "steps": 0}, {"radius": .02, "steps": 17},
                                   {"radius": .02, "steps": 1.5}, {"radius": .02, "steps": True}))
def test_box_steps_refuse_what_they_cannot_mean(given):
    with pytest.raises(ValueError, match="box steps"):
        box(1, 1, 1, **given)


def _record(build):
    from greenware.record.schema import PartsRecord

    a = Asset("crate")
    a.material("wood", base_color="#8A6B4A")
    build(a)
    return PartsRecord.model_validate(a.to_record(source="0" * 64, params={}))


def _levels(middle, count=3):
    def build(a):
        a.part(box(1, 1, 1), group="body", material="wood", at=(0, 0, .5))
        a.part(box(.2, .2, .2), group="detail", material="wood", at=(0, 0, 1.1))
        a.part(box(.3, .3, .1), group="middle", material="wood", at=(0, 0, 1.05))
        a.part(box(.4, .4, .4), group="lid", material="wood", at=(0, 0, 1.2))
        a.levels(count, body="keep", detail=drop(1), middle=middle, lid=drop(2))
    return _record(build)


def test_a_stand_in_can_leave_again():
    """Public issue 42: the middle distance has a stand-in of its own."""
    from greenware.levels.rules import level_count, present

    record = _levels(show_from(1, until=2))
    assert level_count(record) == 3
    groups = [[p.group for p, there in zip(record.parts, present(record, k)) if there] for k in range(3)]
    assert groups == [["body", "detail", "lid"], ["body", "middle", "lid"], ["body"]]
    assert record.levels.rules["middle"].model_dump(exclude_none=True) == {"show_from": 1, "until": 2}
    plain = _levels(show_from(1))
    assert [p for p in present(plain, 2)] == [True, False, True, False]
    assert plain.levels.rules["middle"].model_dump(exclude_none=True) == {"show_from": 1}


def test_a_stand_in_that_never_leaves_is_refused():
    for until in (1, 0, True, 1.5):
        with pytest.raises(ValueError, match="whole number above 1"):
            show_from(1, until=until)
    with pytest.raises(ValueError, match="past the last of 3"):
        _levels(show_from(1, until=3))


def test_a_ring_that_was_capped_says_so_and_solids_do_not():
    from greenware.ops.build import ring_warnings

    def said(profile):
        return ring_warnings(_record(lambda a: a.part(revolve(profile), group="washer", material="wood")))

    (warning,) = said(RING)
    assert warning.startswith("washer: this revolve has no hole") and "repeat the first point" in warning
    assert not said(RING + RING[:1])
    for solid in ([(0, 0), (.5, 0), (.5, .1), (0, .1)], [(.3, 0), (.3, 1)], [(.3, 0), (.35, .5), (.3, 1)],
                  [(.04, .01), (.04, 0), (.05, 0), (.05, .01)], [(.2, 0), (.25, .1), (.25, .3), (.2, .4)]):
        assert not said(solid), solid


@pytest.mark.parametrize("given,words", ((None, "None. Does the helper"), ([box(1, 1, 1)] * 4, "a list of 4"),
                                         (box, "box itself. Call it"), ("box", "a str")))
def test_part_says_what_it_was_given(given, words):
    with pytest.raises(TypeError, match="part\\(\\) takes one shape such as box") as e:
        Asset("crate").part(given, group="g", material="frame")
    assert words in str(e.value)


def test_running_out_of_memory_is_not_blamed_on_the_program(tmp_path):
    """Bane's full build stopped this way on a busy PC, and the step told his author to change him."""
    program = tmp_path / "hungry.gw.py"
    program.write_text("def build(p):\n    raise MemoryError('Unable to allocate 4.00 MiB')\n", encoding="utf-8")
    with pytest.raises(GreenwareError) as stopped:
        gw.build(program=str(program), out=str(tmp_path / "out"))
    assert "free memory" in stopped.value.next and "Unable to allocate" in stopped.value.message


def test_piped_output_is_utf8():
    done = subprocess.run([sys.executable, "-m", "greenware", "discover", "--ids", "kind:revolve", "--json"],
                          capture_output=True, timeout=60)
    assert done.returncode == 0
    done.stdout.decode("utf-8")
    code = ("import sys; from greenware.ops import cli; cli.app = lambda: (lambda *a, **k: print('0\\u00b0 \\u00b7')); "
            "cli.main([])")
    import os

    env = {k: v for k, v in os.environ.items() if k not in ("PYTHONIOENCODING", "PYTHONUTF8")}
    done = subprocess.run([sys.executable, "-c", code], capture_output=True, timeout=60, env=env)
    assert done.stdout.decode("utf-8").strip() == "0° ·", done.stderr


CRANE = '''from greenware import Asset, box, hinge, slide


def build(p):
    a = Asset("crane")
    a.material("steel", base_color="#C8A24A")
    base = a.part(box(.4, .4, 1), group="mast", material="steel", at=(0, 0, .5))
    jib = a.part(box(.1, 2, .1, at=(0, -1, 0)), group="jib", material="steel", on=base, at=(0, 0, .5),
                 moves=hinge("-x", (0, 80)))
    a.part(box(.2, .2, .2), group="hook", material="steel", on=jib, at=(0, -1.8, -.2), moves=slide("+y", (0, 1)))
    a.attach("tip", on=jib, at=(0, -2, 0))
    return a
'''


@pytest.fixture(scope="module")
def crane(tmp_path_factory):
    folder = tmp_path_factory.mktemp("crane")
    (folder / "crane.gw.py").write_text(CRANE, encoding="utf-8")
    result = gw.build(program=str(folder / "crane.gw.py"), out=str(folder / "out"), pictures=False)
    return folder / "out" / "crane", result


def test_a_build_can_skip_its_pictures(crane):
    """Public issue 40."""
    folder, result = crane
    assert result.pictures == [] and not list(folder.rglob("*.png")) and result.timing_s["pictures"] == 0
    assert "not drawn, as asked" in result.text()
    drawn = gw.build(program=str(folder.parent.parent / "crane.gw.py"), out=str(folder.parent))
    assert (folder / "sheet.png").is_file() and drawn.fingerprint == result.fingerprint
    assert drawn.output_id == result.output_id and drawn.levels == result.levels
    again = gw.build(program=str(folder.parent.parent / "crane.gw.py"), out=str(folder.parent), pictures=False)
    assert not (folder / "sheet.png").exists(), "an older build's sheet must not pass for this one's"
    assert gw.check(bundle=str(folder)).ok and again.fingerprint == result.fingerprint
    with pytest.raises(GreenwareError, match="extremes"):
        gw.build(program=str(folder.parent.parent / "crane.gw.py"), out=str(folder.parent), extremes=2, pictures=False)


def test_a_pose_moves_the_joint_and_what_rides_on_it(crane):
    from greenware.bundle.read import open_bundle
    from greenware.ops.picture import _asset_source
    from greenware.view.posed import pose_bundle

    folder, _ = crane
    stored, record, places, _, _ = _asset_source(str(folder))
    up, points = pose_bundle(stored, places, {"jib": 80})
    low, high = up.bounds()
    t = np.radians(80)
    assert np.allclose(points["tip"], [0, -2 * np.cos(t), 1 + 2 * np.sin(t)], atol=1e-6)
    assert high[2] > 2.9 and stored.bounds()[1][2] < 1.2, "the jib lifts, and the bundle stays at rest"
    out, _ = pose_bundle(stored, places, {"hook": 1})
    hook = [pos for p, pos, _ in out.at_rest() if p.node == "hook"][0]
    rest = [pos for p, pos, _ in stored.at_rest() if p.node == "hook"][0]
    assert np.allclose(hook - rest, [0, 0, -1], atol=1e-6)  # +Y in the program is -Z in the GLB
    with open_bundle(folder) as again:
        assert np.allclose(again.bounds(), stored.bounds())


def test_a_posed_picture_draws_and_refuses_what_it_cannot(crane):
    folder, _ = crane
    from PIL import Image, ImageChops

    view = [{"eye": [6, -3, 1.5], "target": [0, -.5, 1.4]}]
    rest = gw.picture(bundle=str(folder), views=view, name="rest", each=True)
    up = gw.picture(bundle=str(folder), views=view, name="up", each=True, pose={"jib": 60})
    a, b = (Image.open(folder / "pictures" / f"{n}.1.png").convert("RGB") for n in ("rest", "up"))
    assert ImageChops.difference(a, b).getbbox() and any("posed: jib 60°" in n for n in up.notes) and not rest.notes
    for pose, words in (({"jib": 81}, "degrees from 0 to 80"), ({"arm": 3}, "not a moving part"), ({}, "no moving part"),
                        ({"jib": True}, "degrees from 0 to 80")):
        with pytest.raises(GreenwareError, match=words):
            gw.picture(bundle=str(folder), views=view, pose=pose)
    with pytest.raises(GreenwareError, match="takes no pose"):
        gw.picture(bundle=str(folder), kind="sheet", pose={"jib": 5})


def test_discovery_answers_a_pose_search_with_the_pose_argument():
    notes = " ".join(str(n) for n in gw.discover(query="picture open pose").model_dump(mode="json")["notes"])
    assert "pose={'door': 80}" in notes and "target engine" not in notes


def test_a_damaged_search_model_falls_back_to_words(monkeypatch, tmp_path):
    """Damage inside the compressed data raises zlib's own error, not a zip error."""
    from greenware.examples import meaning, search

    whole = Path(meaning.__file__).with_name("blink.zip")
    with ZipFile(whole) as archive:
        start = archive.getinfo("vectors.i8").header_offset + 100
    raw = bytearray(whole.read_bytes())
    raw[start:start + 200] = bytes(200)
    with pytest.raises(zlib.error), ZipFile(BytesIO(raw)) as archive:
        archive.read("vectors.i8")
    (tmp_path / "blink.zip").write_bytes(raw)
    monkeypatch.setattr(meaning, "files", lambda _: tmp_path)
    meaning._table.cache_clear()
    try:
        assert meaning._table() is None
        assert any(row["id"] == "example:dove/kestrel" for row in search("motorcycle"))
    finally:
        meaning._table.cache_clear()


def test_piped_errors_keep_their_escapes():
    code = ("import sys; from greenware.ops import cli\n"
            "try: cli.main(['discover'])\n"
            "except SystemExit: pass\n"
            "print(sys.stderr.errors, file=sys.stdout)")
    ran = subprocess.run([sys.executable, "-c", code], capture_output=True, encoding="utf-8")
    assert ran.stdout.strip().splitlines()[-1] == "backslashreplace", ran.stderr
