"""compare_views measures saved pictures. The expected numbers here come from NumPy or from how each picture was made."""
from __future__ import annotations

import ast
import json
from pathlib import Path
import subprocess
import sys

import numpy as np
from PIL import Image
import pytest

import greenware
from greenware.errors import GreenwareError
from greenware.measure.report import REPORT_CHARS

ROOT = Path(__file__).resolve().parents[1]


@pytest.fixture(autouse=True)
def here(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)


def save(name: str, pixels) -> str:
    Image.fromarray(np.asarray(pixels, np.uint8)).save(name)
    return name


def noise(seed: int, height: int = 60, width: int = 80) -> np.ndarray:
    return np.random.default_rng(seed).integers(40, 200, (height, width, 3), dtype=np.uint8)


def refused(**given) -> GreenwareError:
    with pytest.raises(GreenwareError) as caught:
        greenware.compare_views("review", **given)
    assert caught.value.code == "BAD_ARGUMENT" and caught.value.next.strip()
    assert not Path("review").exists() and not list(Path().glob(".gw-*")), "a refusal leaves nothing behind"
    return caught.value


def test_a_known_change_is_found_and_measured():
    before = noise(1)
    after = before.copy()
    after[20:30, 50:62, 1] += 30
    after[5, 7] = 255 - after[5, 7] // 2
    view = greenware.compare_views("review", before=save("a.png", before), after=save("b.png", after),
                                   options={"regions": {"patch": [45, 18, 20, 20], "still": [0, 40, 80, 20]}}).views["view"]
    delta = np.abs(before.astype(int) - after)
    assert view["compared"] == "frame" and view["px"] == 4800 and "silhouette_iou" not in view
    assert view["changed_px"] == np.count_nonzero(delta.max(axis=2) >= 18) == 121
    assert view["mean_delta"] == pytest.approx(delta.max(axis=2).mean(), abs=1e-3)
    assert view["rms"] == pytest.approx(np.sqrt((delta ** 2).mean()), abs=1e-4)
    assert view["regions"]["patch"] == {"box": [45, 18, 20, 20], "changed_px": 120, "max_delta": 30,
                                        "rms": pytest.approx(np.sqrt(120 * 900 / 1200), abs=1e-4)}
    assert view["regions"]["still"]["changed_px"] == view["regions"]["still"]["rms"] == 0
    assert [row["box"] for row in view["largest_changes"]] == [[50, 20, 12, 10], [7, 5, 1, 1]]


def test_the_threshold_is_the_smallest_change_that_counts():
    flat = np.full((10, 10, 3), 100)
    step = flat.copy()
    step[0, :3, 0], step[1, :4, 2] = 117, 82  # 17 up, 18 down
    a, b = save("a.png", flat), save("b.png", step)
    assert greenware.compare_views("one", before=a, after=b).views["view"]["changed_px"] == 4
    assert greenware.compare_views("two", before=a, after=b, options={"threshold": 17}).views["view"]["changed_px"] == 7


def test_the_files_show_the_change():
    before = np.full((40, 50, 3), 90)
    after = before.copy()
    after[10:14, 20:26] = 200
    result = greenware.compare_views("review", before=save("a.png", before), after=save("b.png", after),
                                     options={"regions": {"spot": [18, 8, 10, 8]}})
    whole = json.loads(Path(result.report).read_text(encoding="utf-8"))["views"]["view"]
    assert (whole["before"], whole["after"], whole["settings"]) == ("a.png", "b.png", {"regions": {"spot": [18, 8, 10, 8]}})
    folder = Path(result.folder) / whole["folder"]
    with Image.open(folder / "change.png") as image:
        lit = np.asarray(image).any(axis=2)
    assert np.array_equal(lit, (before != after).any(axis=2))
    with Image.open(folder / whole["regions"]["spot"]["crop"]) as image:
        crop = np.asarray(image)
    assert crop.shape == (8, 38, 3)
    assert np.array_equal(crop[:, :10], before[8:16, 18:28]) and np.array_equal(crop[:, 14:24], after[8:16, 18:28])
    assert result._image_bytes == (Path(result.pictures[0]).read_bytes(),)


def cutout(left: int, *, height: int = 40, width: int = 60) -> np.ndarray:
    pixels = np.full((height, width, 4), (120, 90, 60, 0))
    pixels[10:30, left:left + 20, 3] = 255
    return pixels


def test_a_moved_outline_is_measured_by_alpha_background_and_masks():
    a, b = cutout(15), cutout(18)
    save("a.png", a), save("b.png", b)
    for name, pixels in (("a", a), ("b", b)):
        inside = pixels[:, :, 3:] > 0
        save(f"{name}-flat.png", np.where(inside, pixels[:, :, :3], 250))
        save(f"{name}-mask.png", inside[:, :, 0] * 255)
    views = greenware.compare_views("review", pairs={
        "alpha": {"before": "a.png", "after": "b.png", "alpha": True},
        "background": {"before": "a-flat.png", "after": "b-flat.png", "background": [250, 250, 250]},
        "masks": {"before": "a-flat.png", "after": "b-flat.png", "masks": ["a-mask.png", "b-mask.png"]},
    }).views
    for name, view in views.items():
        assert view["compared"] == name
        assert view["px"] == 23 * 20 and view["changed_px"] == 2 * 3 * 20
        assert view["silhouette_iou"] == pytest.approx(17 / 23, abs=1e-6)
        assert view["edge_p95_px"] == 3 and view["max_delta"] == 0


def test_edge_distance_agrees_with_measuring_every_pair_of_edge_pixels():
    y, x = np.mgrid[:50, :70]
    shapes = [((x - 33) / 21) ** 2 + ((y - 25) / 14) ** 2 < 1, ((x - 36) / 17) ** 2 + ((y - 23) / 16) ** 2 < 1]

    def edge(shape):
        middle = shape[1:-1, 1:-1]
        around = np.stack([shape[1 + i:49 + i, 1 + j:69 + j] for i in (-1, 0, 1) for j in (-1, 0, 1)])
        return np.argwhere(middle & ~around.all(axis=0)) + 1

    a, b = map(edge, shapes)
    apart = np.linalg.norm(a[:, None] - b[None], axis=2)
    expected = np.percentile(np.concatenate([apart.min(axis=1), apart.min(axis=0)]), 95)
    for name, shape in zip("ab", shapes):
        save(f"{name}.png", np.dstack([np.full((50, 70, 3), 80), shape * 255]))
    view = greenware.compare_views("review", before="a.png", after="b.png", options={"alpha": True}).views["view"]
    assert view["edge_p95_px"] == pytest.approx(expected, abs=1e-3)
    assert view["silhouette_iou"] == pytest.approx((shapes[0] & shapes[1]).sum() / (shapes[0] | shapes[1]).sum(), abs=1e-6)


@pytest.mark.parametrize("shift", [(0, 0), (3, 2), (-4, 1), (5, -6)])
def test_a_shifted_window_onto_the_same_surface_shows_no_change(shift):
    dx, dy = shift
    world = noise(3, 100, 120)
    a, b = world[20:70, 20:80], world[20 + dy:70 + dy, 20 + dx:80 + dx]
    options = {"sensor_shift": [dx, dy], "regions": {"middle": [10, 10, 20, 20]}}
    view = greenware.compare_views("review", before=save("a.png", a), after=save("b.png", b), options=options).views["view"]
    assert view["box"] == [max(dx, 0), max(dy, 0), 60 - abs(dx), 50 - abs(dy)]
    assert view["px"] == (60 - abs(dx)) * (50 - abs(dy)) and view["max_delta"] == 0


def test_a_pattern_fixed_to_the_screen_shows_under_a_shift():
    world = np.full((60, 80, 3), 100)
    stripes = np.zeros((40, 50, 3), int)
    stripes[:, ::2, 0] = 8
    a, b = world[5:45, 5:55] + stripes, world[5:45, 6:56] + stripes
    view = greenware.compare_views("review", before=save("a.png", a), after=save("b.png", b),
                                   options={"sensor_shift": [1, 0], "threshold": 3}).views["view"]
    assert view["changed_px"] == view["px"] == 49 * 40 and view["rms"] == pytest.approx(8 / 3 ** 0.5, abs=1e-4)


def test_a_transparent_picture_is_compared_as_it_is_shown():
    clear, solid = np.full((8, 8, 4), (200, 100, 0, 128)), np.full((8, 8, 3), (0, 0, 0))
    solid[:] = [round(c * 128 / 255 + 10 * 127 / 255) for c in (200, 100, 0)]
    a, b = save("a.png", clear), save("b.png", solid)
    error = refused(before=a, after=b)
    assert "a.png is partly transparent" in str(error) and "matte" in error.next
    view = greenware.compare_views("review", before=a, after=b, options={"matte": [10, 10, 10]}).views["view"]
    assert view["max_delta"] <= 1


def test_a_pair_overrides_the_shared_settings():
    a, b = save("a.png", cutout(15)), save("b.png", cutout(15))
    views = greenware.compare_views("review", options={"alpha": True, "threshold": 40}, pairs={
        "cut": {"before": a, "after": b}, "whole": {"before": a, "after": b, "alpha": None, "matte": [0, 0, 0]}}).views
    assert (views["cut"]["compared"], views["whole"]["compared"]) == ("alpha", "frame")


def test_the_largest_answer_stays_within_the_report_limit():
    rng = np.random.default_rng(5)
    before = np.zeros((900, 900, 3), np.uint8)
    after = before.copy()
    for y in range(10, 900, 200):
        after[y:y + 90, 100:890] = rng.integers(100, 255, (90, 790, 3))
    a, b = save("a.png", before), save("b.png", after)
    regions = {f"{'r' * 63}{i}": [100 + i, 100, 790, 790] for i in range(8)}
    result = greenware.compare_views("review", pairs={f"{'v' * 62}{i:02}": {"before": a, "after": b} for i in range(16)},
                                     options={"regions": regions, "background": [0, 0, 1], "tolerance": 0})
    assert len(result.views) == 16 and len(result.model_dump_json()) <= REPORT_CHARS
    assert len(result.text()) <= REPORT_CHARS


def test_wrong_files_are_named_with_their_cause():
    good = save("good.png", noise(1))
    save("small.png", noise(1, 30, 40))
    Path("folder").mkdir()
    Path("notes.png").write_text("not a picture")
    whole = Path(good).read_bytes()
    Path("cut.png").write_bytes(whole[:len(whole) // 2])
    Image.fromarray(np.arange(4800, dtype=np.uint16).reshape(60, 80)).save("deep.png")
    Image.new("RGB", (4097, 4096)).save("huge.png")
    frames = [Image.new("RGB", (80, 60), (i * 60, 0, 0)) for i in range(3)]
    frames[0].save("moving.webp", save_all=True, append_images=frames[1:], lossless=True)
    for name, cause in {"gone.png": "there is no picture at gone.png", "folder": "folder is a folder",
                        "notes.png": "notes.png is not a picture", "cut.png": "cut.png is damaged or cut short",
                        "deep.png": "deep.png holds 16-bit", "huge.png": "huge.png is too large",
                        "moving.webp": "moving.webp holds 3 frames",
                        "small.png": "good.png is 80 by 60 pixels, and small.png is 40 by 30"}.items():
        assert cause in str(refused(before=good, after=name)), name
    away = str(refused(before=good, after=str(Path("gone.png").resolve())))
    assert "gone.png" in away and str(Path.cwd()) not in away


@pytest.mark.parametrize("options, cause", [
    ({"colour": 1}, "options has no setting 'colour'"),
    ({"threshold": 0}, "threshold takes a whole number from 1 to 255"),
    ({"threshold": True}, "threshold takes"),
    ({"tolerance": 5}, "tolerance without the background"),
    ({"background": [1, 2]}, "background takes three whole numbers"),
    ({"masks": ["good.png"]}, "masks takes two picture files"),
    ({"alpha": True, "background": [0, 0, 0]}, "alpha and background, which each say what is foreground"),
    ({"alpha": True}, "good.png is opaque everywhere"),
    ({"background": [120, 120, 120], "tolerance": 255}, "good.png has no foreground by its background"),
    ({"sensor_shift": [0.5, 0]}, "sensor_shift takes two whole numbers"),
    ({"sensor_shift": [80, 0]}, "leaves nothing that both"),
    ({"sensor_shift": [1, 0], "alpha": True}, "a shifted sensor is compared over the whole frame"),
    ({"sensor_shift": [2, 0], "regions": {"edge": [0, 0, 5, 5]}}, "region edge is [0, 0, 5, 5], and the part both"),
    ({"regions": {"three": [1, 2, 3]}}, "regions takes up to 8 boxes"),
    ({"regions": {"out": [70, 0, 11, 5]}}, "region out is [70, 0, 11, 5]"),
    ({"regions": {"flat": [0, 0, 0, 5]}}, "region flat is"),
    ({"regions": {str(i): [0, 0, 1, 1] for i in range(9)}}, "regions takes up to 8 boxes"),
])
def test_wrong_settings_are_refused(options, cause):
    good = save("good.png", noise(1))
    assert cause in str(refused(before=good, after=good, options=options))


def test_wrong_pairs_are_refused():
    good = save("good.png", noise(1))
    pair = {"before": good, "after": good}
    assert "needs two pictures" in str(refused(before=good))
    assert "pairs together with before or after" in str(refused(before=good, pairs={"a": pair}))
    assert "pairs has 0 views" in str(refused(pairs={}))
    assert "pairs has 17 views" in str(refused(pairs={str(i): pair for i in range(17)}))
    assert "view a does not name two pictures" in str(refused(pairs={"a": {"before": good}}))
    assert "cannot name a view" in str(refused(pairs={"a\nb": pair}))
    assert "view a has no setting 'heat'" in str(refused(pairs={"a": {**pair, "heat": 1}}))


def test_an_existing_folder_is_kept():
    good = save("good.png", noise(1))
    Path("review").mkdir()
    Path("review/mine.txt").write_text("kept")
    with pytest.raises(GreenwareError, match="DESTINATION_EXISTS"):
        greenware.compare_views("review", before=good, after=good)
    assert [p.name for p in Path("review").iterdir()] == ["mine.txt"]


def test_every_route_refuses_alike():
    from helpers.three_ways import every_route

    good = save("good.png", noise(1))
    error = every_route("compare_views", out="review", pairs={"a": {"before": good, "after": "gone.png"}})["error"]
    assert error["code"] == "BAD_ARGUMENT" and "gone.png" in error["message"]


# OpenCV compares pictures and nothing else: it never loads with Greenware, and no build uses it.

def _cv2_imports(path: Path) -> bool:
    return any((isinstance(node, ast.Import) and any(a.name.split(".")[0] == "cv2" for a in node.names))
               or (isinstance(node, ast.ImportFrom) and (node.module or "").split(".")[0] == "cv2")
               for node in ast.walk(ast.parse(path.read_bytes())))


def test_only_the_shared_helper_imports_opencv():
    package = ROOT / "src/greenware"
    assert [p.relative_to(package).as_posix() for p in package.rglob("*.py") if _cv2_imports(p)] == ["measure/_pictures.py"]


BUILD = """
import json, sys
class Block:
    def find_spec(self, name, path=None, target=None):
        if name.split(".")[0] == "cv2":
            raise ImportError("blocked: " + name)
if sys.argv[1] == "blocked":
    sys.meta_path.insert(0, Block())
import greenware
from greenware.guide import catalog
from greenware.ops.table import load_all
load_all(collection=True)
greenware.discover(query="compare pictures")
built = greenware.build("plain.gw.py", out="out-" + sys.argv[1], pictures=False)
print(json.dumps({"loaded": "cv2" in sys.modules, "bundle": built.bundle}))
"""


def test_a_build_neither_loads_nor_needs_opencv():
    Path("plain.gw.py").write_text(
        "import sys\nfrom greenware import Asset, box\n\ndef build(p):\n    assert 'cv2' not in sys.modules\n"
        "    a = Asset('plain')\n    a.part(box(.2, .3, .4), group='body', material='wood')\n    return a\n")
    glbs = []
    for how in ("plain", "blocked"):
        run = subprocess.run([sys.executable, "-c", BUILD, how], capture_output=True, text=True, timeout=120)
        assert run.returncode == 0, run.stdout + run.stderr
        answer = json.loads(run.stdout.strip().splitlines()[-1])
        assert answer["loaded"] is False
        bundle = Path(answer["bundle"])
        glbs.append({p.name: p.read_bytes() for p in bundle.glob("*.glb")})
        assert not [p for p in bundle.rglob("*.json") if "opencv" in p.read_text(encoding="utf-8")]
    assert glbs[0] and glbs[0] == glbs[1]


@pytest.mark.parametrize("module", [None, "empty"])
def test_a_broken_opencv_is_named(monkeypatch, module):
    import types

    good = save("good.png", noise(1))
    monkeypatch.setitem(sys.modules, "cv2", module and types.ModuleType("cv2"))
    error = refused(before=good, after=good)
    assert "OpenCV" in str(error) and "greenware doctor" in error.next
