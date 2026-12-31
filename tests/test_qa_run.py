"""qa_run and what it measures with: motion, change left after movement, and bright marks.

Every picture here is made in the test, so each number is known before it is measured."""
from __future__ import annotations

import json
from pathlib import Path
import re

import numpy as np
from PIL import Image
import pytest

import greenware
from greenware.errors import Fault, GreenwareError
from greenware.measure import capture, flow, sparkles, temporal, vision
from greenware.measure.report import REPORT_CHARS

FULL = np.ones((120, 160), bool)


@pytest.fixture(autouse=True)
def here(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)


def world(seed: int = 3) -> np.ndarray:
    """A wall of soft coloured blocks, larger than any picture taken of it."""
    blocks = np.random.default_rng(seed).integers(60, 160, (40, 50, 3), dtype=np.uint8)
    return np.kron(blocks, np.ones((6, 6, 1), np.uint8))


def seen_from(x: int, y: int = 0, wall=None) -> np.ndarray:
    return (world() if wall is None else wall)[y:y+120, x:x+160].copy()


def save(name: str, pixels, dtype=np.uint8) -> str:
    Path(name).parent.mkdir(parents=True, exist_ok=True)
    Image.fromarray(np.asarray(pixels, dtype)).save(name)
    return name


def write(views: list[dict], **more) -> str:
    Path("set").mkdir(exist_ok=True)
    Path("set/captures.json").write_text(json.dumps({"schema": "greenware.capture/1", "views": views, **more}))
    return "set/captures.json"


def pair(name: str = "front", **more) -> dict:
    return {"name": name, "before": "a.png", "after": "b.png", **more}


def reviewed(views: list[dict], out: str = "review", more: dict | None = None, **options) -> dict:
    result = greenware.qa_run(write(views, **(more or {})), out, **options)
    return json.loads(Path(result.report).read_text(encoding="utf-8"))


def refused(manifest: str = "set/captures.json", **options) -> GreenwareError:
    with pytest.raises(GreenwareError) as caught:
        greenware.qa_run(manifest, "review", **options)
    assert caught.value.code == "BAD_ARGUMENT" and caught.value.next.strip()
    assert not Path("review").exists() and not list(Path().glob(".gw-*"))
    return caught.value


# Motion

def test_known_movement_a_pause_and_a_still_region():
    places = [10, 13, 16, 16, 21]

    def frames():
        for number, x in zip(range(40, 45), places):
            image = seen_from(x)
            image[:30, :30] = 90
            yield number, image

    rows = temporal.measure(frames(), {"wall": [40, 40, 110, 70], "plain": [2, 2, 26, 26]})
    wall, plain = rows["wall"], rows["plain"]
    assert [step["frame"] for step in wall["steps"]] == [41, 42, 43, 44]
    assert [step["median_px"] for step in wall["steps"]] == pytest.approx([3, 3, 0, 5], abs=0.1)
    assert wall["repeated"] == [43] and wall["largest_change"] == 44 and wall["not_followed"] == 0
    assert plain["repeated"] == [41, 42, 43, 44] and plain["not_followed"] == 4
    expected = np.abs(seen_from(13).astype(int) - seen_from(10))[40:110, 40:150].max(axis=2).mean()
    assert wall["steps"][0]["mean_delta"] == pytest.approx(expected, abs=1e-3)


@pytest.mark.parametrize("frames, regions, cause", [
    ([], None, "there is no frame to measure"),
    ([(0, seen_from(0))], None, "there is only one frame"),
    ([(0, seen_from(0)), (1, seen_from(0)[:100])], None, "frame 1 is 160 by 100 pixels, and the one before it is 160 by 120"),
    ([(0, seen_from(0))], {"door": [100, 0, 70, 20]}, "region door is [100, 0, 70, 20], and the frame is 160 by 120"),
    ([(0, seen_from(0))], {"door": [0, 0, 7, 20]}, "at least 8 pixels"),
    ([(0, seen_from(0))], {"door": [0, 0, 7.5, 20]}, "regions takes up to 8 boxes"),
])
def test_frames_that_cannot_be_measured_are_refused(frames, regions, cause):
    with pytest.raises(Fault) as caught:
        temporal.measure(iter(frames), regions)
    assert cause in f"{caught.value} {caught.value.next}"


def clip(name: str, places: list[int]) -> str:
    import cv2

    writer = cv2.VideoWriter(name, cv2.CAP_OPENCV_MJPEG, cv2.VideoWriter_fourcc(*"MJPG"), 25, (160, 120))
    assert writer.isOpened()
    for x in places:
        writer.write(seen_from(x))
    writer.release()
    return name


def test_a_video_is_measured_by_its_own_frame_numbers():
    report = temporal.review(clip("pan.avi", [0, 2, 4, 6, 6, 10, 14]), "motion", start=2, stop=7)
    row = report["regions"]["frame"]
    assert report["fps"] == 25 and [step["frame"] for step in row["steps"]] == [3, 4, 5, 6]
    assert [step["median_px"] for step in row["steps"]] == pytest.approx([2, 0, 4, 4], abs=0.2)
    assert row["repeated"] == [4]
    assert json.loads(Path("motion/motion.json").read_text()) == report and Path("motion/timeline.png").is_file()


def test_a_video_that_cannot_be_read_names_its_cause(monkeypatch):
    clip("pan.avi", [0, 2, 4])
    clip("empty.avi", [])
    Path("notes.mp4").write_text("not a video")
    Path("folder").mkdir()
    whole = Path("pan.avi").read_bytes()
    Path("cut.avi").write_bytes(whole[:300])
    for given, cause in [
        ({"clip": "gone.mp4"}, "there is no video at gone.mp4"),
        ({"clip": "folder"}, "folder is a folder, not a video"),
        ({"clip": "notes.mp4"}, "notes.mp4 cannot be read as a video"),
        ({"clip": "pan.avi", "start": 5}, "pan.avi ends after 3 frames, before frame 5"),
        ({"clip": "pan.avi", "stop": 9}, "pan.avi ends after 3 frames, before frame 8"),
        ({"clip": "pan.avi", "start": 2}, "there is only one frame"),
        ({"clip": "pan.avi", "start": -1}, "start is -1, not a frame number"),
        ({"clip": "pan.avi", "start": 1, "stop": 2}, "hold fewer than two frames"),
        ({"clip": "pan.avi", "out": "folder"}, "folder already exists"),
    ]:
        with pytest.raises(Fault, match=re.escape(cause)) as caught:
            temporal.review(**{"out": "motion", **given})
        assert caught.value.next.strip() and not Path("motion").exists(), given
    for name in ("empty.avi", "cut.avi"):
        with pytest.raises(Fault, match="cannot be read as a video|holds no frame that can be read"):
            temporal.review(name, "motion")


def test_a_long_clip_is_refused_before_it_is_read(monkeypatch):
    import cv2

    name = clip("pan.avi", list(range(10)))
    monkeypatch.setattr(temporal, "CLIP_PIXELS", 5 * 160 * 120)
    real, read = cv2.VideoCapture, []

    class Watched:
        def __init__(self, *args):
            self.held = real(*args)

        def __getattr__(self, name):
            if name == "read":
                read.append(1)
            return getattr(self.held, name)

    monkeypatch.setattr(cv2, "VideoCapture", Watched)
    with pytest.raises(Fault, match="asks for 10 frames of 19,200 pixels") as caught:
        temporal.review(name, "motion")
    assert "a stop of at most 5" in caught.value.next and not read
    assert len(temporal.review(name, "motion", stop=5)["regions"]["frame"]["steps"]) == 4
    assert len(read) == 5


def test_movement_is_taken_out_and_a_light_that_changed_is_left():
    before, after = seen_from(4, 2), seen_from(0, 0)
    after[60:100, 100:150] += 40
    summary, left = flow.motion_residual(before, after)
    assert summary["moved_px"] == pytest.approx(20 ** 0.5, abs=0.2)
    assert summary["followed"] > 0.5 and summary["raw_mean"] > 10
    lit, rest = left[64:94, 102:144], left[8:50, 8:150]
    assert np.nanmedian(lit) == pytest.approx(40, abs=2) and np.nanmedian(rest) < 2
    plain = np.full((40, 40, 3), 90, np.uint8)
    assert flow.motion_residual(plain, plain + 9)[0] == {"followed": 0.0, "moved_px": None, "raw_mean": None,
                                                         "left_mean": None, "left_p95": None}


# Bright marks

def marked(x: int, speck=None, streak=None) -> np.ndarray:
    """The soft wall with a painted dot that belongs to it, and marks at fixed places on the screen."""
    wall = np.asarray(Image.fromarray(world()).resize((300, 240), Image.Resampling.BICUBIC)).copy()
    wall[60, 70] = 250
    image = seen_from(x, 0, wall)
    if speck:
        image[speck[1], speck[0]] = 255
    if streak:
        image[streak[1], streak[0]:streak[0]+12] = 255
    return image


def test_marks_are_told_from_paint_and_from_the_edge_of_a_light():
    shots = [marked(10), marked(12, (100, 90), (30, 100)), marked(14)]
    clean = sparkles.prepare(marked(12), FULL)
    before, frame, after = (sparkles.prepare(shot, FULL) for shot in shots)
    found = sparkles.find(frame, clean)
    sparkles.follow(found["marks"], before, frame, after)
    told = {tuple(mark["pixel"]): (mark["kind"], mark["other_side"], mark["motion"]) for mark in found["marks"]}
    assert told.pop((100, 90)) == ("point", "not there", "one frame only")
    assert told.pop((58, 60)) == ("point", "also there", "lasts")
    (at, rest), = told.items()
    assert at[1] == 100 and 30 <= at[0] < 42 and rest == ("streak", "not there", "one frame only")
    step = np.full((60, 60, 3), 40, np.uint8)
    step[:, 30:] = 220
    edge = sparkles.prepare(step, np.ones((60, 60), bool))
    assert sparkles.find(edge, edge)["marks"] == []


def test_marks_outside_the_foreground_or_on_a_plain_wall_are_not_judged():
    image = marked(12, (100, 90))
    mask = FULL.copy()
    mask[90, 101] = False
    bare = sparkles.prepare(marked(12), mask)
    assert (100, 90) not in [tuple(m["pixel"]) for m in sparkles.find(sparkles.prepare(image, mask), bare)["marks"]]
    mark, = (m for m in sparkles.find(sparkles.prepare(image, FULL), bare)["marks"] if m["pixel"] == [100, 90])
    assert mark["other_side"] == "not seen"
    plain = np.full((80, 80, 3), 90, np.uint8)
    lit = plain.copy()
    lit[40, 40] = 250
    quiet, frame = (sparkles.prepare(p, np.ones((80, 80), bool)) for p in (plain, lit))
    marks = sparkles.find(frame, quiet)["marks"]
    sparkles.follow(marks, quiet, frame, quiet)
    assert [m["motion"] for m in marks] == ["unclear"]


def test_a_picture_full_of_specks_stays_bounded_and_says_so():
    dots = np.zeros((900, 900, 3), np.uint8)
    dots[2::3, 2::3] = 255
    frame = sparkles.prepare(dots, np.ones((900, 900), bool))
    found = sparkles.find(frame, frame)
    assert found["bright_px"] > 65_536 and found["cutoff"] == 256 and found["marks"] == []
    few = sparkles.prepare(dots[:120, :120], np.ones((120, 120), bool))
    found = sparkles.find(few, few)
    assert found["marks_found"] > len(found["marks"]) == sparkles.MOST_MARKS


# The operation

def test_data_pictures_say_what_changed_and_on_which_object():
    save("set/a.png", seen_from(0))
    after = seen_from(0)
    after[20:30, 20:40] += 50
    save("set/b.png", after)
    ids = np.zeros((120, 160), np.uint8)
    ids[10:60, 10:60], ids[70:110, 100:150] = 1, 2
    save("set/ids.png", ids)
    depth = np.full((120, 160), 2000)
    far = depth.copy()
    far[80:100, 110:130] += 25
    save("set/da.png", depth, np.uint16), save("set/db.png", far, np.uint16)
    straight, tilted = np.zeros((120, 160, 3)), np.zeros((120, 160, 3))
    straight[:, :, 2] = tilted[:, :, 2] = 1
    tilted[70:110, 100:150] = [np.sin(np.radians(20)), 0, np.cos(np.radians(20))]
    for name, way in (("na", straight), ("nb", tilted)):
        save(f"set/{name}.png", np.rint((way + 1) * 127.5))
    view = pair(ids="ids.png", depth=["da.png", "db.png"], depth_scale=0.001, depth_threshold=0.01,
                normals=["na.png", "nb.png"], regions={"lamp": [15, 15, 40, 40]})
    row = reviewed([view], more={"labels": {"1": "lamp", "2": "door"}})["views"]["front"]
    assert row["changed_px"] == row["regions"]["lamp"]["changed_px"] == 200
    assert row["depth"] == {"px": 19200, "changed_px": 400, "mean": pytest.approx(0.025 * 400 / 19200, abs=1e-6), "p95": 0,
                            "max": pytest.approx(0.025)}
    assert row["normals"]["changed_px"] == 40 * 50 and row["normals"]["max"] == pytest.approx(20, abs=0.5)
    door, lamp = row["objects"]["most_changed"]
    assert (door["label"], door["changed_px"], door["box"]) == ("door", 2000, [100, 70, 50, 40])
    assert door["by"] == {"picture": 0, "depth": 400, "normals": 2000}
    assert (lamp["label"], lamp["changed_px"], lamp["px"], lamp["box"]) == ("lamp", 200, 2500, [20, 20, 20, 10])
    for name in ("change", "depth", "normals", "before", "after", "region-0"):
        assert Path("review/view-000", f"{name}.png").is_file()


def test_large_ids_are_read_from_colour():
    save("set/a.png", seen_from(0)), save("set/b.png", seen_from(3))
    ids = np.zeros((120, 160, 3), np.uint8)
    ids[:, 80:] = [70, 3, 1]
    save("set/ids.png", ids)
    objects = reviewed([pair(ids="ids.png")])["views"]["front"]["objects"]
    assert [row["id"] for row in objects["most_changed"]] == [70 + 3 * 256 + 65536]
    assert objects["background_px"] > 0 and objects["changed"] == 1


def sequence(stuck: int | None = None, speck: int | None = None, **more) -> list[dict]:
    views = []
    for i in range(6):
        before = marked(10 + 2 * i)
        after = marked(10 + 2 * (i - 1)) if i == stuck else marked(10 + 2 * i, (100, 90) if i == speck else None)
        save(f"set/a/{i}.png", before), save(f"set/b/{i}.png", after)
        views.append({"name": f"pan {i}", "before": f"a/{i}.png", "after": f"b/{i}.png", "sequence": "pan",
                      "frame": 100 + 5 * i, **more})
    return views


def test_a_sequence_shows_the_frame_that_stuck_and_the_one_that_flashed():
    report = reviewed(sequence(stuck=4, speck=2), sparkles=40, flow=True)
    motion, = report["sequences"]
    assert motion["frames"] == [100, 105, 110, 115, 120, 125]
    assert motion["before"]["regions"]["frame"]["repeated"] == []
    assert motion["new_repeats"] == motion["after"]["regions"]["frame"]["repeated"] == [120]
    assert motion["after"]["flashes"] == [{"frame": 110, "marks": 1, "not_on_other_side": 1}]
    assert motion["before"]["flashes"] == []
    assert [row["frame"] for row in motion["after"]["flow"]] == [105, 110, 115, 120, 125]
    assert max(row["left_mean"] for row in motion["before"]["flow"]) < 3 < min(r["raw_mean"] for r in motion["before"]["flow"])
    assert any("stands still after, where it moved before: frames 120" in line for line in report["warnings"])
    assert any("bright marks in one frame only, after: frames 110" in line for line in report["warnings"])
    for name in ("before.png", "after.png", "before-flow.png", "after-flow.png"):
        assert Path("review/sequence-000", name).is_file()
    assert Path("review/view-002/sparkles.png").is_file()


def test_views_are_only_a_sequence_with_the_same_camera_light_and_split():
    views = sequence()
    for view in views[3:]:
        view["camera"] = "side"
    assert [row["frames"] for row in reviewed(views)["sequences"]] == [[100, 105, 110], [115, 120, 125]]


def test_what_should_be_looked_at_first_is_said():
    save("set/a.png", seen_from(0)), save("set/b.png", seen_from(3))
    sharp = np.kron(np.random.default_rng(1).integers(40, 200, (60, 80, 3), dtype=np.uint8), np.ones((2, 2, 1), np.uint8))
    save("set/sharp.png", sharp)
    save("set/soft.png", np.asarray(Image.fromarray(sharp).resize((40, 30)).resize((160, 120))))
    report = reviewed([pair(camera="near"), pair("copied", camera="far", split="holdout"),
                       {**pair("alike", camera="near", split="holdout"), "before": "sharp.png", "after": "sharp.png"},
                       {**pair("blurred", camera="low", split="holdout"), "before": "sharp.png", "after": "soft.png"}])
    text = "\n".join(report["warnings"])
    assert "less fine detail after, in the frame or a region: blurred" in text
    assert "repeat a training picture exactly, so they test nothing new: copied" in text
    assert "with the camera, light, pose and sequence of a training view: alike" in text
    assert report["views"]["alike"]["detail_kept"]["frame"] == 1 and report["views"]["blurred"]["detail_kept"]["frame"] < 0.5
    assert report["splits"]["holdout"]["views"] == 3 and report["splits"]["train"]["views"] == 1


def test_the_page_shows_names_as_text_and_links_only_its_own_files():
    save("set/a.png", seen_from(0)), save("set/b.png", seen_from(3))
    greenware.qa_run(write([pair("<script>alert(1)</script>", regions={"<b>": [0, 0, 9, 9]})], asset="<i>x"), "review")
    page = Path("review/index.html").read_text(encoding="utf-8")
    assert "<script" not in page and "<b>" not in page and "<i>" not in page and "&lt;script&gt;" in page
    links = re.findall(r'(?:src|href)="([^"]+)"', page)
    assert links and all(Path("review", link).is_file() for link in links)


def test_the_largest_answer_stays_within_the_report_limit():
    save("set/a.png", np.zeros((8, 8, 3))), save("set/b.png", np.full((8, 8, 3), 200))
    long = {"camera": "c" * 64, "light": "l" * 64, "pose": "p" * 64}
    views = [pair(f"{'v' * 61}{i:03}", **long, sequence=f"{'s' * 61}{i // 2:03}", frame=i,
                  split="holdout" if i % 4 < 2 else "train") for i in range(256)]
    result = greenware.qa_run(write(views), "review")
    assert result.views == 256 and len(result.model_dump_json()) <= REPORT_CHARS and len(result.text()) <= REPORT_CHARS
    assert result._image_bytes == (Path("review/overview.png").read_bytes(),)


def test_too_much_work_is_refused_before_any_picture_is_decoded(monkeypatch):
    save("set/a.png", seen_from(0)), save("set/b.png", seen_from(3))
    save("set/m.png", FULL * 255)
    manifest = write([pair(), pair("masked", masks=["m.png", "m.png"])])
    decoded, real = [], vision.load_side
    monkeypatch.setattr(vision, "load_side", lambda *given: decoded.append(given[0]) or real(*given))
    monkeypatch.setattr(capture, "WORK_PIXELS", 6 * 160 * 120 - 1)
    error = refused(manifest)
    assert "set/captures.json names 6 pictures" in str(error) and "every second frame" in error.next and not decoded
    monkeypatch.setattr(capture, "WORK_PIXELS", 6 * 160 * 120)
    assert greenware.qa_run(manifest, "review").views == 2 and len(decoded) == 4


def test_wrong_files_are_named_with_their_cause():
    save("set/a.png", seen_from(0)), save("set/b.png", seen_from(3))
    save("set/small.png", seen_from(0)[:60, :80]), save("set/grey.png", FULL * 9), save("outside.png", seen_from(0))
    whole = Path("set/a.png").read_bytes()
    Path("set/cut.png").write_bytes(whole[:len(whole) // 2])
    Path("set/clip.mp4").write_bytes(b"\0\0\0 ftypisom")
    for more, cause in [
        ({"after": "gone.png"}, "there is no picture at set/gone.png"),
        ({"after": "cut.png"}, "set/cut.png is damaged or cut short"),
        ({"after": "clip.mp4"}, "set/clip.mp4 is not a picture that can be read here"),
        ({"after": "small.png"}, "view front: set/a.png is 160 by 120 pixels, and set/small.png is 80 by 60"),
        ({"after": ""}, "view front has an empty file name"),
        ({"after": "b\0.png"}, "a file name cannot hold that character"),
        ({"after": "../outside.png"}, "names '../outside.png', which is not inside the manifest's folder"),
        ({"after": str(Path("outside.png").resolve())}, "which is not inside the manifest's folder"),
        ({"ids": "gone.png"}, "view front: there is no picture at set/gone.png"),
        ({"ids": "small.png"}, "set/small.png is 80 by 60 pixels, and the view's pictures are 160 by 120"),
        ({"depth": ["a.png", "grey.png"]}, "set/a.png is a PNG of kind RGB, and it should be 8-bit or 16-bit grey"),
        ({"normals": ["a.png", "grey.png"]}, "set/grey.png is a PNG of kind L, and it should be RGB"),
        ({"ids": "clip.mp4"}, "set/clip.mp4 is not a PNG"),
    ]:
        write([{**pair(), **more}])
        assert cause in str(refused()), more


def test_a_wrong_manifest_is_refused_where_it_is_wrong():
    save("set/a.png", seen_from(0)), save("set/b.png", seen_from(3))
    assert "there is no manifest at gone.json" in str(refused("gone.json"))
    assert "set/a.png is not UTF-8 text" in str(refused("set/a.png"))
    write([pair()])
    error = refused("set")
    assert "set is a folder, not a capture manifest" in str(error) and "set/captures.json" in error.next
    for text, cause in [("{\n 'a': 1}", "is not JSON: line 2, column 2"), ('{"a": 1, "a": 2}', "gives 'a' twice"),
                        ("[]", "the manifest is wrong"), ("{}", "schema is missing")]:
        Path("set/captures.json").write_text(text)
        assert cause in str(refused()), text
    for views, cause in [
        ([], "views is wrong"),
        ([pair(split="test")], "views[0].split is wrong"),
        ([pair(), {"name": "x", "before": "a.png"}], "views[1].after is missing"),
        ([pair(colour=3)], "views[0].colour is not a field a manifest has"),
        ([pair(sensor_shift=[1, 0])], "views[0].sensor_shift is not a field a manifest has"),
        ([pair(threshold=0)], "view front: threshold takes a whole number from 1 to 255"),
        ([pair(regions={"r": [0, 0, 900, 5]})], "region r is [0, 0, 900, 5], and the part both pictures show"),
        ([pair(), pair()], "two views are named front"),
        ([pair("a\nb")], "a view's name is 'a\\nb'"),
        ([pair(sequence="s")], "view front gives sequence without frame"),
        ([pair(frame=1)], "view front gives frame without sequence"),
        ([pair(sequence="s", frame=1)], "sequence s has one frame for camera -, light - and split train"),
        ([pair(str(f), sequence="s", frame=f) for f in (1, 2, 4)], "sequence s goes from frame 2 to 4"),
        ([pair("x", sequence="s", frame=1), pair("y", sequence="s", frame=1)], "sequence s goes from frame 1 to 1"),
    ]:
        write(views)
        assert cause in str(refused()), cause
    write([pair()])
    assert "sparkles is 0" in str(refused(sparkles=0))
    assert "no view is part of a sequence" in str(refused(flow=True))


def test_an_existing_folder_is_kept():
    save("set/a.png", seen_from(0)), save("set/b.png", seen_from(3))
    Path("review").mkdir()
    with pytest.raises(GreenwareError, match="DESTINATION_EXISTS"):
        greenware.qa_run(write([pair()]), "review")
    assert list(Path("review").iterdir()) == []
    kept = Path("set/captures.json").read_bytes()
    with pytest.raises(GreenwareError, match="DESTINATION_EXISTS"):
        greenware.qa_run("set/captures.json", "set/captures.json")
    assert Path("set/captures.json").read_bytes() == kept


def test_a_report_names_no_folder_of_this_computer():
    save("set/a.png", seen_from(0)), save("set/b.png", seen_from(3))
    greenware.qa_run(str(Path(write([pair()])).resolve()), "review")
    home = str(Path.cwd()).replace("\\", "/")
    for name in ("qa.json", "index.html"):
        assert home not in Path("review", name).read_text(encoding="utf-8").replace("\\\\", "/")


def test_the_guide_has_every_field_and_its_manifest_runs():
    text = (Path(__file__).resolve().parents[1] / "docs/qa.md").read_text(encoding="utf-8")
    manifest = json.loads(re.search(r"```json\n(.*?)```", text, re.S)[1])
    for view in manifest["views"]:
        save(f"set/{view['before']}", seen_from(0)), save(f"set/{view['after']}", seen_from(1))
    Path("set/captures.json").write_text(json.dumps(manifest))
    assert greenware.qa_run("set/captures.json", "review").views == len(manifest["views"])
    fields = (set(capture.View.model_fields) | set(capture.Manifest.model_fields)) - {"version", "views"}
    assert [name for name in sorted(fields) if f"`{name}`" not in text] == []
    entry = json.dumps(greenware.discover(ids=["api:qa_run"]).model_dump(mode="json"))
    assert [name for name in sorted(fields) if name not in entry] == []
    for number in (f"| {capture.MOST_VIEWS} |", f"{capture.WORK_PIXELS // 10**6} million pixels",
                   f"{temporal.CLIP_PIXELS // 10**6:,} million pixels"):
        assert number in text
