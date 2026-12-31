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


def test_the_guide_points_a_small_rounded_box_to_the_cheap_bevel():
    """Public issue 41. bevel already cuts a box's edges back in 44 triangles, where a radius takes 972."""
    from greenware import bevel

    def count(shape):
        return len(np.asarray(draw(shape).indices).reshape(-1, 3))

    assert count(bevel(box(1, 1, 1), .02, segments=1)) == 44 and count(box(1, 1, 1, radius=.02)) == 972
    entry = gw.discover(ids=["kind:box"]).model_dump(mode="json")["entries"][0]
    assert "segments=1" in str(entry)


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


def _crane(folder):
    (folder / "crane.gw.py").write_text(CRANE, encoding="utf-8")
    result = gw.build(program=str(folder / "crane.gw.py"), out=str(folder / "out"), pictures=False)
    return folder / "out" / "crane", result


@pytest.fixture(scope="module")
def crane(tmp_path_factory):
    return _crane(tmp_path_factory.mktemp("crane"))


def test_a_build_can_skip_its_pictures(tmp_path):
    """Public issue 40. It has a crane of its own, since the other tests here add pictures to the one they share."""
    folder, result = _crane(tmp_path)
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


CROSS = """from greenware import Asset, box


def build(p):
    a = Asset("rail")
    a.material("wood", base_color="#8A6B4A"{look})
    a.material("trim", base_color="#C03020")
    a.part(box(1, .1, .1), group="rail", material="wood", at=(0, 0, .5))
    a.part(box(.1, .1, 1), group="post", material="{post}", at=(0, 0, .5))
    return a
"""


@pytest.mark.parametrize("post,look,harmless", (("wood", "", True), ("trim", "", False),
                                                ("wood", ', alpha_mode="BLEND"', False)))
def test_flush_faces_of_one_plain_material_are_told_apart(tmp_path, post, look, harmless):
    """Public issue 46. The harmless pairs hid the ones that flicker."""
    program = tmp_path / "rail.gw.py"
    program.write_text(CROSS.replace("{post}", post).replace("{look}", look), encoding="utf-8")
    made = gw.build(program=str(program), out=str(tmp_path / "out"), pictures=False)
    level = gw.measure(bundle=made.bundle, detail="full").levels[0]
    row = level["flush_faces"][0]
    assert row["materials"] == ["wood", post] and row["looks_same"] is harmless
    line = next(text for text in made.text().splitlines() if text.startswith("overlaps"))
    assert ("may flicker" in line) is not harmless and ("look the same" in line) is harmless
    assert harmless or f"wood on {post}" in line


@pytest.mark.parametrize("second", (
    "cylinder(.1, 1, sides=8, turn=(0, 0, 22.5)), at=(-.1 * cos(pi / 8), 0, 0)",
    "join(tinted(0), tinted(.6)), at=(-.1, 0, 0)",
))
def test_shading_or_colours_deeper_in_a_shape_are_not_called_harmless(tmp_path, second):
    """One material, but a smooth cylinder is lit differently from a flat face, and a join can hold coloured meshes."""
    (tmp_path / "pair.gw.py").write_text(f"""from math import cos, pi
import numpy as np
from greenware import Asset, box, cylinder, join, mesh


def tinted(z):
    p = np.array([[x, y, z + h] for h in (0, .4) for x, y in ((-.1, -.1), (.1, -.1), (.1, .1), (-.1, .1))], float)
    t = [[0, 2, 1], [0, 3, 2], [4, 5, 6], [4, 6, 7]]
    t += [[a, b, b + 4] for a, b in ((0, 1), (1, 2), (2, 3), (3, 0))]
    t += [[a, b + 4, a + 4] for a, b in ((0, 1), (1, 2), (2, 3), (3, 0))]
    return mesh(p, np.array(t), colors=np.tile([1., 0., 0.], (8, 1)))


def build(p):
    a = Asset("pair")
    a.material("steel", base_color="#FFFFFF", metallic=1., roughness=.3)
    a.part(box(.2, .3, 1), group="block", material="steel", at=(-.1, 0, .5))
    a.part({second}, group="other", material="steel")
    return a
""", encoding="utf-8")
    made = gw.build(program=str(tmp_path / "pair.gw.py"), out=str(tmp_path / "out"), pictures=False)
    rows = gw.measure(bundle=made.bundle, detail="full").levels[0]["flush_faces"]
    assert rows and not any(row["looks_same"] for row in rows)


@pytest.mark.parametrize("said", (5, None, [3], "kit"))
def test_an_isolated_programs_list_of_helpers_is_checked(said):
    from greenware.run.isolate import _check_metadata

    raw = {"_modules": [], "_external": [], "_observed": {}, "params": {}, "_outside": said}
    with pytest.raises(GreenwareError):
        _check_metadata(raw, {})
    _check_metadata(raw | {"_outside": ["kit"]}, {})


def test_packages_in_a_folder_of_their_own_are_not_an_authors_helpers(tmp_path, monkeypatch):
    """A locked program's packages are installed to a folder outside every Python installation."""
    from greenware.run.recipe import outside_modules

    for folder, name in (("packages", "gw_installed_piece"), ("mine", "gw_own_helper")):
        (tmp_path / folder).mkdir()
        (tmp_path / folder / f"{name}.py").write_text("", encoding="utf-8")
        monkeypatch.syspath_prepend(str(tmp_path / folder))
        monkeypatch.delitem(sys.modules, name, raising=False)
        __import__(name)
    (tmp_path / "packages" / "thing-1.0.dist-info").mkdir()
    assert outside_modules({"gw_installed_piece", "gw_own_helper", "numpy"}) == ["gw_own_helper"]


def test_a_helper_from_outside_the_folder_is_named(tmp_path):
    """Public issue 45. It built with no word, and the recipe did not hold the helper."""
    street = tmp_path / "street"
    street.mkdir()
    (tmp_path / "kit.py").write_text('RED = "#C03020"\n', encoding="utf-8")
    text = ("import sys\nfrom pathlib import Path\nsys.path.insert(0, str(Path(__file__).resolve().parents[1]))\n"
            "from greenware import Asset, box\nfrom kit import RED\n\n\ndef build(p):\n    a = Asset('lamp')\n"
            "    a.material('red', base_color=RED)\n    a.part(box(.1, .1, 1), group='post', material='red')\n"
            "    return a\n")
    (street / "lamp.gw.py").write_text(text, encoding="utf-8")
    made = gw.build(program=str(street / "lamp.gw.py"), out=str(tmp_path / "out"), pictures=False)
    assert [w for w in made.warnings if w.startswith("kit: imported from outside")]
    (street / "kit.py").write_text('RED = "#C03020"\n', encoding="utf-8")
    (street / "lamp.gw.py").write_text(text.split("sys.path")[0] + text.split("parents[1]))\n")[1], encoding="utf-8")
    beside = gw.build(program=str(street / "lamp.gw.py"), out=str(tmp_path / "out"), pictures=False)
    assert not [w for w in beside.warnings if "outside the program" in w]


@pytest.mark.parametrize("rules, said", [
    ('hook=drop(1), board="keep"', "board would stay, but it is on hook, which is not drawn at level 1"),
    ("hook=drop(1), board=drop(1)", "every group is dropped by then"),
    ("hook=drop(1), board=fold('hook')", "every group is dropped by then"),
])
def test_an_empty_level_names_the_parent_that_took_the_kept_group(tmp_path, rules, said):
    """Issue 49: a kept group that hangs from a dropped one was reported as dropped itself."""
    path = tmp_path / "sign.gw.py"
    path.write_text("from greenware import Asset, box, cylinder, drop, fold\n\n\ndef build(p):\n    a = Asset('sign')\n"
                    "    hook = a.part(cylinder(.01, .05), group='hook', material='metal')\n"
                    "    a.part(box(.4, .02, .3, at=(0, 0, -.2)), group='board', material='wood', on=hook)\n"
                    f"    a.levels(2, {rules})\n    return a\n", encoding="utf-8")
    with pytest.raises(GreenwareError) as e:
        gw.build(program=str(path), out=str(tmp_path / "out"), pictures=False)
    assert said in e.value.message


def test_save_says_where_the_command_line_shows_the_generation():
    """Issue 50: the text report has no generation, and nothing said where to read it."""
    entry = gw.discover(ids=["api:save"]).model_dump_json()
    assert "build --json" in entry and "measure --bundle" in entry
