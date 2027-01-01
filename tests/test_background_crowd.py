"""The background crowd example: people in one piece, one small file, and a browser that chooses levels as Python does."""
import importlib
import json
import shutil
import subprocess
import sys
from pathlib import Path

import cv2
import numpy as np
import pytest

from conftest import validate_glbs
from greenware import build, read
from greenware.crowd import select_lods

ROOT = Path(__file__).resolve().parents[1]
EXAMPLE = ROOT / "examples" / "bystanders"
MODULES = "body", "wardrobe", "pack", "place", "pictures"


@pytest.fixture(scope="module")
def crowd():
    """The example's modules, by name. They leave nothing behind for other tests to import by accident."""
    before, wrote = {m: sys.modules.pop(m, None) for m in MODULES}, sys.dont_write_bytecode
    sys.path.insert(0, str(EXAMPLE))
    sys.dont_write_bytecode = True
    try:
        yield {m: importlib.import_module(m) for m in MODULES}
    finally:
        sys.path.remove(str(EXAMPLE))
        sys.dont_write_bytecode = wrote
        for m, old in before.items():
            sys.modules.pop(m, None)
            if old is not None:
                sys.modules[m] = old


def welded(piece):
    """A piece's points without repeats, and its triangles between them."""
    points, same = np.unique(np.round(piece["points"], 6), axis=0, return_inverse=True)
    return points, same.reshape(-1)[piece["faces"]]


def groups(faces):
    """A number for each point: equal where triangles join them."""
    of = np.arange(faces.max() + 1)
    while True:
        low = of[faces].min(1)
        new = of.copy()
        np.minimum.at(new, faces.ravel(), np.repeat(low, 3))
        new = new[new]
        if (new == of).all():
            return of
        of = new


@pytest.mark.parametrize("level", [0, 1, 2])
def test_arms_legs_and_head_grow_out_of_one_closed_surface(crowd, level):
    wardrobe = crowd["wardrobe"]
    for name, look in wardrobe.LOOKS.items():
        body = wardrobe.person(name, level)[0]
        points, faces = welded(body)
        assert len(set(groups(faces)[np.unique(faces)])) == 1, name
        edges = np.sort(np.concatenate([faces[:, [0, 1]], faces[:, [1, 2]], faces[:, [2, 0]]]), axis=1)
        _, uses = np.unique(edges, axis=0, return_counts=True)
        assert (uses == 2).all(), f"{name} has {int((uses != 2).sum())} open or crowded edges"
        # Both hands, the crown and, in trousers, both ankles belong to it.
        assert points[:, 0].max() > .2 and points[:, 0].min() < -.2
        assert set(body["limb"]) == {0, 1, 2, 3}
        if look[2] in ("trousers", "jeans"):
            low = points[points[:, 2] < .12]
            assert (low[:, 0] > 0).any() and (low[:, 0] < 0).any(), name


def test_a_limb_starts_to_turn_only_gradually_where_it_leaves_the_body(crowd):
    for name in ("shirt", "seated_jumper"):
        for level in range(3):
            body = crowd["wardrobe"].person(name, level)[0]
            share = np.where(body["limb"] >= 2, np.minimum(body["follow"], 1), 0)
            arm = (body["limb"][body["faces"]] >= 2).any(1)
            assert np.ptp(share[body["faces"][arm]], axis=1).max() < .55, (name, level)


@pytest.fixture(scope="module")
def built(tmp_path_factory, crowd):
    """One standing and one seated person, built, checked and packed as the README says."""
    folder = tmp_path_factory.mktemp("crowd")
    shutil.copytree(EXAMPLE, folder / "bystanders", ignore=shutil.ignore_patterns("__pycache__"))
    out = {}
    for name in ("shirt", "seated_jumper"):
        result = build(program=str(folder / "bystanders/people.gw.py"), params={"only": name}, out=str(folder / name),
                       pictures=False)
        data, doc = crowd["pack"].pack(folder / name / "people")
        (folder / f"{name}.glb").write_bytes(data)
        out[name] = {"result": result, "bundle": folder / name / "people", "glb": folder / f"{name}.glb", "doc": doc}
    return out


# The baked shade is part of these. A change here means that the same program no longer gives the same people.
FINGERPRINTS = {"shirt": "a7fe8be95885d4f7e0ae26605047c4f562f1c26cdb1b263ee087003aacde1f58",
                "seated_jumper": "3ed2f49e86c6b94d5a3ae42c313ca726a98cd75f8264d7aba6ac43aa931b558f"}


@pytest.mark.parametrize("name", FINGERPRINTS)
def test_people_and_their_shade_are_the_same_on_every_system(built, name):
    assert json.loads((built[name]["bundle"] / "people.gw.json").read_bytes())["fingerprint"] == FINGERPRINTS[name]


@pytest.mark.parametrize("name", ["shirt", "seated_jumper"])
def test_each_level_is_lighter_and_labels_every_vertex(built, name):
    levels = [read(str(built[name]["bundle"]), level=n) for n in range(3)]
    triangles = [sum(len(np.asarray(p.indices).reshape(-1, 3)) for p in level.parts) for level in levels]
    assert 1500 < triangles[0] < 3000 and triangles[1] < triangles[0] * .65 and triangles[2] < triangles[1] * .45
    for level in levels:
        assert {p.material for p in level.parts} == {name}  # one material can draw the person
        for p in level.parts:
            matter, limb, follow, shade = (np.asarray(p.values[k]) for k in ("matter", "limb", "follow", "shade"))
            assert set(np.unique(matter)) <= set(range(1, 9)) and set(np.unique(limb)) <= {0, 1, 2, 3}
            assert (follow[limb == 0] == 0).all() and follow.max() <= 2
            assert .15 < shade.min() and shade.max() <= 1
    body = levels[0].parts[0]
    place, shade = body.positions, np.asarray(body.values["shade"]).ravel()
    under = (np.abs(place[:, 0]) < .05) & (np.asarray(body.values["matter"]).ravel() == 5)  # between the legs
    chest = (np.asarray(body.values["front"]).ravel() > .9) & (np.asarray(body.values["limb"]).ravel() == 0)
    assert shade[under].min() < shade[chest].mean() - .15


@pytest.mark.parametrize("name, seated", [("shirt", False), ("seated_jumper", True)])
def test_the_packed_file_is_small_valid_and_keeps_places_and_labels(built, crowd, name, seated):
    made = built[name]
    doc, data = made["doc"], made["glb"].read_bytes()
    report, = validate_glbs([made["glb"]])
    assert report["errors"] == 0, report
    person, = doc["extras"]["crowd"]["people"]
    assert person["name"] == name and person["seated"] is seated and len(person["meshes"]) == 3
    assert person["joints"]["neck"][1] == pytest.approx(1.115 if seated else 1.5, abs=1e-3)
    count = sum(doc["accessors"][m["primitives"][0]["attributes"]["POSITION"]]["count"] for m in doc["meshes"])
    corners = sum(doc["accessors"][m["primitives"][0]["indices"]]["count"] for m in doc["meshes"])
    assert len(data) < count * 20 + corners * 2 + 6000
    # The first mesh, as the browser reads it, against the bundle it came from.
    start = 28 + int.from_bytes(data[12:16], "little")
    attributes = doc["meshes"][0]["primitives"][0]["attributes"]

    def stream(accessor, kind, width):
        view = doc["bufferViews"][doc["accessors"][accessor]["bufferView"]]
        return np.frombuffer(data, kind, view["byteLength"] // np.dtype(kind).itemsize, start + view["byteOffset"]).reshape(-1, width)

    place = stream(attributes["POSITION"], "<i2", 4)[:, :3] / 32767 * doc["extras"]["crowd"]["reach"]
    label = stream(attributes["_LABEL"], np.uint8, 12)[:, 8:]
    near = [p for p in read(str(made["bundle"]), level=0).parts]
    want = np.vstack([p.positions for p in near])
    assert place.min(0) == pytest.approx([want[:, 0].min(), want[:, 2].min(), -want[:, 1].max()], abs=1e-4)
    assert place.max(0) == pytest.approx([want[:, 0].max(), want[:, 2].max(), -want[:, 1].min()], abs=1e-4)
    assert set(np.unique(label[:, 0] % 16)) == set(np.unique(np.concatenate([np.ravel(p.values["matter"]) for p in near])))
    assert set(np.unique(label[:, 0] // 16)) == {0, 1, 2, 3}


def test_the_browser_chooses_the_same_levels_as_python():
    node = shutil.which("node")
    assert node, "node is needed to run the crowd page's own rule"
    rng = np.random.default_rng(4)
    sizes = np.concatenate([rng.uniform(0, 400, 200), [260, 90, 286, 234, 99, 81, 0]]).tolist()
    before, cuts = rng.integers(0, 3, len(sizes)).tolist(), [260, 90]
    code = ("import {chooseLevel, inView} from %s;" % json.dumps((ROOT / "tools/crowd/choose.js").as_uri())
            + "const {sizes, before, cuts} = JSON.parse(process.argv[1]);"
            "const box = [1,0,0,5, -1,0,0,5, 0,1,0,5, 0,-1,0,5, 0,0,1,5, 0,0,-1,5];"
            "console.log(JSON.stringify({fresh: sizes.map((s) => chooseLevel(s, cuts)),"
            " later: sizes.map((s, i) => chooseLevel(s, cuts, before[i])),"
            " seen: [inView(box, 0, 0, 0, 1), inView(box, 5.9, 0, 0, 1), inView(box, 6.1, 0, 0, 1), inView(box, 0, 0, -7, 1)]}))")
    ran = subprocess.run([node, "--input-type=module", "-e", code, json.dumps({"sizes": sizes, "before": before, "cuts": cuts})],
                         capture_output=True, text=True, check=True)
    said = json.loads(ran.stdout)
    assert said["fresh"] == select_lods(sizes, cuts).tolist()
    assert said["later"] == select_lods(sizes, cuts, previous=before).tolist() != said["fresh"]
    assert said["seen"] == [True, True, False, False]


def test_places_repeat_give_neighbours_other_faces_and_refuse_too_many(crowd):
    place = crowd["place"]
    people = place.arrange(260)
    assert people == place.arrange(260) != place.arrange(260, seed=8)
    looks = crowd["wardrobe"].LOOKS
    assert len(people) == 260 and {p["look"] for p in people} == set(looks)
    assert len({(p["x"], p["y"], p["z"]) for p in people}) == 260
    assert {p["act"] for p in people} == {"still", "clap", "cheer"} and all(0 <= p["seed"] < 1 for p in people)
    for p in people:
        assert (looks[p["look"]][4] == "sit") == (p["yaw"] == 0)  # the stand faces +Z
    with pytest.raises(SystemExit, match="ask for fewer, or add rows"):
        place.arrange(9000)


# ---- pictures, on sheets drawn here

BACK, SKINS = (150, 150, 150), [(96, 132, 196), (60, 84, 130)]  # BGR


def drawn_faces(apart=60, tilt=0.):
    """Two plain faces on one row with known marks, in shares of a tile from 0 to 100."""
    sheet, marks = np.full((300, 600, 3), BACK, np.uint8), []
    for n, tone in enumerate(SKINS):
        x, y = 150 + 300 * n + 6 * n, 130 + 8 * n
        cv2.ellipse(sheet, (x, y + 25), (72, 100), 0, 0, 360, tone, -1)
        cv2.ellipse(sheet, (x, y - 45), (74, 52), 0, 180, 360, (30, 30, 40), -1)
        drop = round(np.tan(np.radians(tilt)) * apart / 2)
        spots = {"left_eye": (x - apart // 2, y - drop), "right_eye": (x + apart // 2, y + drop), "nose": (x, y + 34),
                 "mouth": (x, y + 58), "chin": (x, y + 100)}
        for eye in ("left_eye", "right_eye"):
            cv2.circle(sheet, spots[eye], 6, (0, 0, 0), -1)
        cv2.line(sheet, (x - 16, y + 58), (x + 16, y + 58), (40, 40, 160), 4)
        marks.append({k: [(a - 300 * n) / 3, b / 3] for k, (a, b) in spots.items()})
    return sheet, {"kind": "faces", "grid": [2, 1], "tiles": marks}


SOURCE = {"made_with": "drawn in a test", "prompt": "none", "date": "today", "rights": "ours", "shows": "no real people"}


def fitted(crowd, tmp_path, sheet, marks, source=SOURCE):
    cv2.imwrite(str(tmp_path / "sheet.png"), sheet)
    made, _ = crowd["pictures"].fit(tmp_path / "sheet.png", marks, source, tmp_path / "out", {}, 95)
    record = json.loads((tmp_path / f"out/{marks['kind']}.json").read_bytes())
    return cv2.imread(str(made), cv2.IMREAD_UNCHANGED), record


def test_every_face_ends_with_its_eyes_and_mouth_where_the_model_has_them(crowd, tmp_path):
    picture, record = fitted(crowd, tmp_path, *drawn_faces())
    assert picture.shape == (256, 512, 4) and record["source"]["rights"] == "ours"
    for n, tone in enumerate(SKINS):
        tile = picture[:, 256 * n:256 * (n + 1)].astype(float)
        for x, y in (crowd["pictures"].FACE["left_eye"], crowd["pictures"].FACE["right_eye"]):
            assert tile[round(y * 256), round(x * 256), :3].max() < 60
        x, y = crowd["pictures"].FACE["mouth"]
        lips = tile[round(y * 256), round(x * 256)]
        assert lips[2] > lips[1] + 70 and lips[3] > 200
        assert tile[8, 8, 3] == 0 and tile[8, 8, :3] == pytest.approx(tone, abs=6)  # plain skin where nothing shows
        linear = (np.array(tone[::-1]) / 255) ** 2.2
        assert record["tiles"][n]["skin"] == pytest.approx(linear, abs=.03)
        assert max(record["tiles"][n]["hair"]) < .05


def test_a_studio_light_and_a_grey_beard_leave_no_edge_on_the_head(crowd, tmp_path):
    """The picture meets the plain skin tone all round, though its own cheeks are darker and it has a gap in its mask."""
    sheet, marks = drawn_faces()
    across = (np.arange(600) % 300 - 150) / 72.
    sheet = np.where((sheet == BACK).all(2)[..., None], sheet, sheet * (1 - .45 * np.clip(abs(across), 0, 1) ** 2)[None, :, None])
    sheet = sheet.astype(np.uint8)
    cv2.circle(sheet, (150, 205), 7, BACK, -1)  # a grey patch of beard, as grey as the background
    picture, record = fitted(crowd, tmp_path, sheet, marks)
    for n in range(2):
        tile = picture[:, 256 * n:256 * (n + 1)].astype(float)
        tone, show = tile[8, 8, :3], tile[..., 3] / 255
        over = tile[..., :3] * show[..., None] + tone * (1 - show[..., None])
        rim = (show > .02) & (show < .98)
        assert rim.any() and np.abs(over[rim] - tone).max() < 9  # no line where it ends
        cheek = over[round(.56 * 256), [round(u * 256) for u in (.28, .5 - .17, .5 + .17, .72)]]
        assert np.abs(cheek / tone - 1).max() < .14  # the light from the side is gone
    assert picture[round((130 + 75 - 130) / 60 * .274 * 256 + .42 * 256), 128, 3] > 200  # no hole at the grey patch


@pytest.mark.parametrize("change, words", [
    (lambda m: m["tiles"][1].update(chin=[None, None]), "tile 1 has no chin"),
    (lambda m: m["tiles"][0].update(left_eye=m["tiles"][0]["right_eye"], right_eye=m["tiles"][0]["left_eye"]), "Swap the two"),
    (lambda m: m["tiles"][0].update(nose=[70, 54]), "looks to one side"),
    (lambda m: m["tiles"][0].update(mouth=[50, 50]), "must follow each other down"),
    (lambda m: m["tiles"][0].update(right_eye=[60, 52]), "leans by"),
    (lambda m: m["tiles"].pop(), "marks have 1 tiles and the sheet has 2"),
])
def test_marks_that_cannot_be_right_are_refused_by_tile(crowd, tmp_path, change, words):
    sheet, marks = drawn_faces()
    change(marks)
    with pytest.raises(SystemExit, match=words):
        fitted(crowd, tmp_path, sheet, marks)
    assert not (tmp_path / "out/faces.json").exists()


def test_a_picture_needs_a_record_of_where_it_came_from(crowd, tmp_path):
    with pytest.raises(SystemExit, match="rights .*why you may use the picture.*shows"):
        fitted(crowd, tmp_path, *drawn_faces(), source={**SOURCE, "rights": " ", "shows": ""})


def drawn_clothes(colour=(128, 128, 128)):
    sheet, tiles = np.full((400, 800, 3), (0, 255, 0), np.uint8), []
    for n, shape in enumerate(("jacket", "hoodie", "shirt", "blazer", "jumper", "cardigan", "dungarees", "dress")):
        x, y = 200 * (n % 4), 200 * (n // 4)
        cv2.rectangle(sheet, (x + 50, y + 20), (x + 150, y + 180), colour, -1)
        cv2.rectangle(sheet, (x + 96, y + 30), (x + 104, y + 170), tuple(int(c * .5) for c in colour), -1)  # a dark placket
        tiles.append({"shape": shape, "neck": 15, "left": 25, "right": 75, "waist": 60, "hem": 85})
    return sheet, {"kind": "garments", "grid": [4, 2], "tiles": tiles}


def test_a_garment_keeps_its_details_and_leaves_plain_cloth_to_the_tint(crowd, tmp_path):
    sheet, marks = drawn_clothes()
    marks["tiles"].reverse()  # the record puts them back in the order that place.py uses
    picture, record = fitted(crowd, tmp_path, sheet, marks)
    assert [t["shape"] for t in record["tiles"]] == list(crowd["pictures"].SHAPES) == list(crowd["place"].SHAPES)
    shirt = picture[:512, 512:768].astype(float)
    assert shirt[200, 128, :3].max() < 100 and shirt[200, 128, 3] > 240  # the placket is in the middle
    assert shirt[200, 40, :3] == pytest.approx([128] * 3, abs=22)
    assert shirt[500, 40, 3] == 0 and shirt[500, 40, 0] == pytest.approx(128, abs=4)  # below the hem


def test_check_names_the_tiles_to_make_again(crowd, tmp_path, capsys):
    pictures = crowd["pictures"]
    sheet, _ = drawn_faces()
    sheet[:, 300:] = np.roll(sheet[:, 300:], -90, axis=0)  # the second head runs out of the top of its tile
    cv2.imwrite(str(tmp_path / "faces.png"), sheet)
    assert pictures.main(["check", str(tmp_path / "faces.png"), "--kind", "faces", "--grid", "2", "1"]) == 1
    said = capsys.readouterr().out
    assert "tile 1 (row 1, column 2): the top is cut off" in said and "tile 0" not in said
    cv2.imwrite(str(tmp_path / "plain.png"), drawn_clothes()[0])
    assert pictures.main(["check", str(tmp_path / "plain.png"), "--kind", "garments", "--grid", "4", "2"]) == 0
    cv2.imwrite(str(tmp_path / "blue.png"), drawn_clothes((200, 90, 60))[0])
    assert pictures.main(["check", str(tmp_path / "blue.png"), "--kind", "garments", "--grid", "4", "2"]) == 1
    assert capsys.readouterr().out.count("the cloth has a colour") == 8


def test_mark_draws_ruler_pages_and_never_writes_over_marks(crowd, tmp_path):
    cv2.imwrite(str(tmp_path / "faces.png"), drawn_faces()[0])
    ask = ["mark", str(tmp_path / "faces.png"), "--kind", "faces", "--grid", "2", "1", "--out", str(tmp_path / "marks")]
    assert crowd["pictures"].main(ask) == 0
    marks = tmp_path / "marks/marks.json"
    blank = json.loads(marks.read_bytes())
    assert (tmp_path / "marks/page-0.png").exists() and len(blank["tiles"]) == 2
    assert set(blank["tiles"][0]) == {"left_eye", "right_eye", "nose", "mouth", "chin"}
    marks.write_text("mine", encoding="utf-8")
    assert crowd["pictures"].main(ask) == 0 and marks.read_text(encoding="utf-8") == "mine"


SHEETS = ROOT / "tools" / "crowd" / "pictures"


@pytest.mark.parametrize("kind, high", [("faces", 256), ("garments", 512)])
def test_the_ready_made_sheets_match_their_records(crowd, kind, high):
    record = json.loads((SHEETS / f"{kind}.json").read_text(encoding="utf-8"))
    sheet = cv2.imdecode(np.fromfile(SHEETS / record["picture"], np.uint8), cv2.IMREAD_UNCHANGED)
    assert sheet.shape == (record["rows"] * high, record["columns"] * 256, 4)
    assert len(record["tiles"]) == record["rows"] * record["columns"]
    assert record["source"]["made_with"] and record["source"]["prompt"] and "CC0" in record["source"]["rights"]
    if kind == "garments":
        assert [t["shape"] for t in record["tiles"]] == list(crowd["place"].SHAPES)
        return
    used = {t for group in record["groups"].values() for t in group}
    for n in range(len(record["tiles"])):  # a tile that no group uses is empty, so that nobody can wear it by mistake
        row, column = divmod(n, record["columns"])
        shows = sheet[row * high:(row + 1) * high, column * 256:(column + 1) * 256, 3].max()
        assert shows == (255 if n in used else 0), n


def test_the_placed_crowd_says_which_sheets_it_was_made_for(tmp_path):
    shutil.copytree(EXAMPLE, tmp_path / "bystanders", ignore=shutil.ignore_patterns("__pycache__"))
    shutil.copytree(SHEETS, tmp_path / "sheets")

    def place(*more):
        subprocess.run([sys.executable, "-B", tmp_path / "bystanders/place.py", "out/crowd.json", "--people", "80", *more],
                       cwd=tmp_path, check=True, capture_output=True, timeout=60)
        return json.loads((tmp_path / "out/crowd.json").read_text(encoding="utf-8"))

    plain = place()
    assert plain["pictures"] == {} and {p["face"] for p in plain["people"]} == {0}
    shown = place("--faces", "sheets/faces.json", "--garments", "sheets/garments.json")
    assert shown["pictures"] == {"faces": "../sheets/faces.json", "garments": "../sheets/garments.json"}
    groups = json.loads((SHEETS / "faces.json").read_text(encoding="utf-8"))["groups"]
    faces = {p["face"] for p in shown["people"]}
    assert len(faces) > 8 and faces <= set(groups["broad"]) | set(groups["slim"])
