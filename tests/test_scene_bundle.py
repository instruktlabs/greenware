"""MS-02: the scene bundle. Each distinct asset is built once, as its own bundle, and the scene's GLB holds one node for
each placement, sharing its asset's mesh. A scene sidecar lists each asset, each placement and the totals.

The review's market street (reviews/claude-code-fable, one merged mesh of 53 parts) is rebuilt here as a scene of
three assets placed 21 times: tests/fixtures/market_street. Its merged program is kept beside it to compare with.

The scene's own files (<scene>.scene.* and the files its program reads) are the same bytes on a second build and on
Windows and Linux, and the pins below hold that. Each asset's bundle under assets/ is an ordinary bundle, whose
recipe.json holds the Python and package versions, so it differs where they do."""
from __future__ import annotations

import hashlib
import json
import shutil
from pathlib import Path

import numpy as np
import pytest

from conftest import ROOT, validate_glbs
from greenware.bundle.read import accessor, parse_glb, read_bundle
from helpers import three_ways as tw

FIXTURE = ROOT / "tests" / "fixtures" / "market_street"
SCENE = "programs/market_street.scene.gw.py"
FOLDER = Path("out/market_street")
OWN = ["market_street.scene.gw.json", "market_street.scene.glb", "market_street.scene.json",
       "market_street.scene.files.json", "market_street.scene.gw.py"]
SOURCES = ["house.gw.py", "kit.py", "road.gw.py", "street_lamp.gw.py"]

# The market street's fingerprint and its GLB's SHA-256, pinned on Windows (Python 3.13), to be the same on the Linux test machine's
# Linux. The fingerprint covers each asset's rounded geometry; the digest covers the GLB's exact bytes. Two pins, so a
# miss says which moved.
PINNED_FINGERPRINT = "1a6fee54c29be35ec963486fd840c27b3d09c2c0a62047f160ad5cf8dcc5f27b"
PINNED_GLB = "9dd4e89075aa3da4a11c75fc97879d631361419565ff81166221d3b7988fe413"


@pytest.fixture
def street(tmp_path, monkeypatch) -> Path:
    """A workspace holding the market street's programs."""
    ws = tmp_path / "ws"
    shutil.copytree(FIXTURE, ws / "programs")
    monkeypatch.chdir(ws)
    return ws


def good(answer: dict) -> dict:
    assert "error" not in answer, answer
    return answer


def sidecar(folder: Path = FOLDER) -> dict:
    return json.loads((folder / "market_street.scene.gw.json").read_bytes())


def tree(folder: Path) -> dict[str, bytes]:
    return {p.relative_to(folder).as_posix(): p.read_bytes() for p in sorted(folder.rglob("*")) if p.is_file()}


def world(doc: dict, binary: bytes, node: int, parent=np.eye(4)) -> list[tuple[str, np.ndarray]]:
    """Each primitive's positions under `node`, in the GLB's frame, by its material's name."""
    from greenware.bundle.read import _quat_matrix

    n = doc["nodes"][node]
    m = np.eye(4)
    if "rotation" in n:
        m[:3, :3] = _quat_matrix(n["rotation"])
    m[:3, 3] = n.get("translation", [0, 0, 0])
    m = parent @ m
    out = []
    if "mesh" in n:
        for p in doc["meshes"][n["mesh"]]["primitives"]:
            pos = accessor(doc, binary, p["attributes"]["POSITION"]).astype(np.float64)
            out.append((doc["materials"][p["material"]]["name"], pos @ m[:3, :3].T + m[:3, 3]))
    for c in n.get("children", []):
        out += world(doc, binary, c, m)
    return out


# The market street ------------------------------------------------------------------------------------------------

def test_the_market_street_is_three_assets_placed_21_times_on_all_three_routes(street):
    answer = good(tw.every_route("build", before=lambda: shutil.rmtree("out", ignore_errors=True), program=SCENE))
    assert tw.LAST_IMAGES == []
    assert answer["scene"] == "market_street" and answer["placements"] == 21 and answer["files"] == OWN
    side = sidecar()
    rows = [(a["asset"], a["program"], a["placed"], a["parts"], a["bundle"]) for a in side["assets"]]
    assert [(a["asset"], a["program"], a["placed"], a["parts"]) for a in answer["assets"]] == [r[:4] for r in rows]
    assert rows == [("road", "road.gw.py", 1, 1, "assets/road"), ("house", "house.gw.py", 8, 2, "assets/house"),
                    ("street_lamp", "street_lamp.gw.py", 12, 3, "assets/street_lamp")]
    assert sum(a["placed"] * a["parts"] for a in answer["assets"]) == 53  # the merged program's parts
    assert answer["fingerprint"] == side["fingerprint"]
    assert side["greenware"] == "scene-sidecar-1" and side["source"] == answer["source"]
    assert [a["source"] for a in side["assets"]] == [a["source"] for a in answer["assets"]]

    # The merged program draws what the scene's placements draw, in one mesh by material.
    merged = good(tw.sdk("build", program="programs/market_street.gw.py", out="merged"))
    totals = side["totals"]
    assert totals["triangles"] == merged["levels"][0]["triangles"]
    assert totals["triangles_stored"] == sum(a["triangles"] for a in side["assets"]) < totals["triangles"]
    assert totals["draw_calls"] == sum(a["placed"] * a["draw_calls"] for a in side["assets"])

    names = sorted(p.relative_to(FOLDER).as_posix() for p in FOLDER.iterdir())
    assert names == ["assets", *sorted(OWN + SOURCES)]
    assert sorted(p.name for p in (FOLDER / "assets").iterdir()) == ["house", "road", "street_lamp"]
    print(json.dumps({"fingerprint": answer["fingerprint"], "totals": totals,
                      "merged": [merged["levels"][0]["triangles"], merged["levels"][0]["draw_calls"]]}))


def test_the_scenes_glb_stores_each_assets_mesh_once_and_places_it_where_the_merged_program_drew_it(street):
    answer = good(tw.sdk("build", program=SCENE))
    good(tw.sdk("build", program="programs/market_street.gw.py", out="merged"))
    side = sidecar()
    raw = (FOLDER / "market_street.scene.glb").read_bytes()
    doc, binary = parse_glb(raw)
    assert doc["asset"]["extras"] == {"greenware": {
        "sidecar": "market_street.scene.gw.json",
        "sha256": hashlib.sha256((FOLDER / "market_street.scene.gw.json").read_bytes()).hexdigest()}}
    assert b"EXT_mesh_gpu_instancing" not in raw and "extensionsUsed" not in doc

    # Each asset's own GLB, stored once: its meshes and accessors, and no more.
    own = [parse_glb((FOLDER / a["bundle"] / f"{a['asset']}.glb").read_bytes())[0] for a in side["assets"]]
    assert len(doc["meshes"]) == sum(len(d["meshes"]) for d in own) == 3
    assert len(doc["accessors"]) == sum(len(d["accessors"]) for d in own)
    # One node for each placement, at the root of the scene, sharing its asset's mesh.
    roots = doc["scenes"][0]["nodes"]
    assert roots == [p["node"] for p in side["placements"]] and len(roots) == 21
    assert [doc["nodes"][n]["mesh"] for n in roots] == [p["asset"] for p in side["placements"]]
    assert [doc["nodes"][n]["name"] for n in roots[:3]] == ["road.0", "house.1", "house.2"]
    for n, p in zip(roots, side["placements"]):
        x, y, z = p["at"]
        assert doc["nodes"][n]["translation"] == [x, z, -y + 0.0] and doc["nodes"][n]["rotation"] == [0, 0, 0, 1]

    # Where every copy is drawn: the merged program's mesh, material by material.
    merged, merged_bin = parse_glb(Path("merged/market_street/market_street.glb").read_bytes())
    def by_material(rows):
        out = {}
        for name, pos in rows:
            out.setdefault(name, []).append(pos)
        return {k: np.concatenate(v) for k, v in out.items()}
    placed = by_material([row for n in roots for row in world(doc, binary, n)])
    drawn = by_material(world(merged, merged_bin, merged["scenes"][0]["nodes"][0]))
    assert placed.keys() == drawn.keys() == {"stone", "plaster", "roof", "metal"}
    for name in drawn:  # as many vertices, in the same bounds, about the same middle
        a, b = placed[name], drawn[name]
        assert a.shape == b.shape, name
        for f in (np.min, np.max, np.mean):
            assert np.abs(f(a, axis=0) - f(b, axis=0)).max() < 1e-4, (name, f.__name__)
    assert side["totals"]["triangles"] == sum(len(accessor(doc, binary, p["indices"])) // 3
                                                for n in roots for p in doc["meshes"][doc["nodes"][n]["mesh"]]["primitives"])


def test_each_distinct_asset_is_its_own_bundle_as_its_own_build_makes_it(street):
    good(tw.sdk("build", program=SCENE))
    for row in sidecar()["assets"]:
        bundle = read_bundle(FOLDER / row["bundle"])
        assert bundle.asset == row["asset"] and bundle.sidecar["fingerprint"] == row["fingerprint"]
        assert not any(p.suffix == ".png" for p in (FOLDER / row["bundle"]).iterdir())  # no sheets: its own build draws them
        alone = good(tw.sdk("build", program=f"programs/{row['program']}", params=row["params"], out="alone"))
        assert (alone["fingerprint"], alone["source"]) == (row["fingerprint"], row["source"]), row["asset"]
    assert good(tw.sdk("check", bundle=str(FOLDER / "assets/street_lamp"), trust=True))["ok"] is True
    assert sidecar()["assets"][2]["triangles"] == alone["levels"][0]["triangles"]


def test_the_scene_bundle_is_the_same_bytes_on_a_second_build_in_a_fresh_folder(street, tmp_path):
    first = good(tw.sdk("build", program=SCENE))
    held = tree(FOLDER)
    again = tmp_path / "again"
    shutil.copytree(street / "programs", again / "elsewhere")
    second = good(tw.sdk("build", program=str(again / "elsewhere/market_street.scene.gw.py"), out=str(again / "o")))
    assert tree(again / "o/market_street") == held
    assert (first["fingerprint"], first["source"]) == (second["fingerprint"], second["source"])
    # Nothing of the machine, the folder or the hour, in the scene's own files.
    for name in OWN:
        text = held[name].decode("utf-8", errors="replace")
        for word in (str(street), str(tmp_path), str(Path.home()), "timing", "generation", "recipe_id"):
            assert word not in text, (name, word)
    print(json.dumps({"glb_sha256": hashlib.sha256(held["market_street.scene.glb"]).hexdigest(),
                      "fingerprint": first["fingerprint"]}))


def test_the_khronos_validator_passes_the_scenes_glb(street):
    good(tw.sdk("build", program=SCENE))
    (report,) = validate_glbs([(FOLDER / "market_street.scene.glb").resolve()])
    assert report["errors"] == 0 and report["warnings"] == 0, report
    print(json.dumps(report))


def test_the_market_streets_fingerprint_and_bytes_are_pinned(street):
    built = good(tw.sdk("build", program=SCENE))
    glb = hashlib.sha256((FOLDER / "market_street.scene.glb").read_bytes()).hexdigest()
    assert built["fingerprint"] == PINNED_FINGERPRINT
    assert glb == PINNED_GLB


def test_the_folder_builds_the_scene_again(street, tmp_path):
    first = good(tw.sdk("build", program=SCENE))
    copy = tmp_path / "handed"
    shutil.copytree(FOLDER, copy)
    again = good(tw.sdk("build", program=str(copy / "market_street.scene.gw.py"), out=str(tmp_path / "o"), trust=True))
    assert (again["fingerprint"], again["source"]) == (first["fingerprint"], first["source"])


def test_a_second_build_in_the_same_folder_replaces_the_first(street):
    first = good(tw.sdk("build", program=SCENE))
    text = Path(SCENE).read_text(encoding="utf-8").replace('"lamps": 12', '"lamps": 6')
    Path(SCENE).write_text(text, encoding="utf-8", newline="\n")
    second = good(tw.sdk("build", program=SCENE))
    assert second["placements"] == 15 and second["fingerprint"] != first["fingerprint"]
    inventory = json.loads((FOLDER / "market_street.scene.files.json").read_bytes())["files"]
    assert {n: hashlib.sha256((FOLDER / n).read_bytes()).hexdigest() for n in inventory} == inventory
    assert sidecar()["fingerprint"] == second["fingerprint"]


# Other kinds of asset, and one program with other parameters -----------------------------------------------------

PAINTED = '''import numpy as np
from greenware import Asset, box

PARAMS = {"red": 220}


def build(p):
    a = Asset("painted")
    tex = np.zeros((8, 8, 4), dtype=np.uint8)
    tex[:, :] = (30, 110, 220, 255)
    tex[:4, :4] = (int(p.red), 40, 30, 255)
    a.material("panel", base_map=tex)
    a.part(box(0.5, 0.5, 0.4, at=(0, 0, 0.2)), group="crate", material="panel")
    return a
'''
KINDS = '''from greenware import Scene


def build(p):
    scene = Scene("kinds")
    for i, name in enumerate(["box.gw.py", "cabinet.gw.py", "character.gw.py", "painted.gw.py"]):
        handle = scene.asset(name)
        scene.place(handle, at=(i * 3, 0, 0))
        scene.place(handle, at=(i * 3, 4, 0), turn=(10, 20, 135))
    scene.place(scene.asset("painted.gw.py"), at=(0, 8, 0), params={"red": 40})
    return scene
'''


def test_moving_parts_a_skeleton_and_textures_are_shared_too(workspace):
    Path("programs/painted.gw.py").write_text(PAINTED, encoding="utf-8")
    Path("programs/kinds.scene.gw.py").write_text(KINDS, encoding="utf-8")
    answer = good(tw.three_ways("build", program="programs/kinds.scene.gw.py"))
    folder = Path(answer["bundle"])
    side = json.loads((folder / "kinds.scene.gw.json").read_bytes())
    assert [(a["asset"], a["placed"], a["bundle"]) for a in side["assets"]] == [
        ("box", 2, "assets/box"), ("cabinet", 2, "assets/cabinet"), ("character", 2, "assets/character"),
        ("painted", 2, "assets/painted"), ("painted", 1, "assets/painted.2")]
    (report,) = validate_glbs([(folder / "kinds.scene.glb").resolve()])
    assert report["errors"] == 0 and report["warnings"] == 0, report
    raw = (folder / "kinds.scene.glb").read_bytes()
    doc, binary = parse_glb(raw)
    own = [parse_glb((folder / a["bundle"] / f"{a['asset']}.glb").read_bytes())[0] for a in side["assets"]]
    for key in ("meshes", "materials", "textures", "images"):
        assert len(doc.get(key, [])) == sum(len(d.get(key, [])) for d in own), key
    # Each copy its own bones; the test clip stays behind, and nothing of it is left in the file.
    assert len(doc["skins"]) == 2 and "animations" not in doc
    a, b = (doc["skins"][i]["joints"] for i in range(2))
    assert len(a) == len(b) and not set(a) & set(b)
    used = {i for m in doc["meshes"] for p in m["primitives"] for i in [p["indices"], *p["attributes"].values()]}
    used |= {s["inverseBindMatrices"] for s in doc["skins"]}
    assert used == set(range(len(doc["accessors"])))
    views = {a["bufferView"] for a in doc["accessors"]} | {i["bufferView"] for i in doc.get("images", [])}
    assert views == set(range(len(doc["bufferViews"])))
    assert sum(v["byteLength"] for v in doc["bufferViews"]) + 3 * len(doc["bufferViews"]) >= len(binary)
    # A skinned copy is two nodes at the scene's root: one places it, and holds its bones; one holds its mesh and
    # skin, unmoved, as glTF has it. The sidecar names both.
    skinned = [p for p in side["placements"] if side["assets"][p["asset"]]["asset"] == "character"]
    assert len(skinned) == 2 and all(p["mesh_node"] != p["node"] for p in skinned)
    assert all("mesh_node" not in p for p in side["placements"] if p not in skinned)
    for p in skinned:
        placing, holding = doc["nodes"][p["node"]], doc["nodes"][p["mesh_node"]]
        assert {p["node"], p["mesh_node"]} <= set(doc["scenes"][0]["nodes"])
        assert "mesh" not in placing and "translation" in placing and placing["children"]
        assert "mesh" in holding and "skin" in holding and not {"translation", "rotation", "children"} & set(holding)
    assert len(doc["nodes"]) == sum(a["placed"] * len(d["nodes"]) for a, d in zip(side["assets"], own)) + 2
    turned = doc["nodes"][side["placements"][1]["node"]]["rotation"]
    from greenware.bundle.frame import TO_GLTF
    from greenware.bundle.glb import quaternion
    from greenware.draw.mesh import rotation
    c = TO_GLTF
    assert np.allclose(turned, quaternion(c @ rotation((10, 20, 135)) @ c.T), atol=1e-12)
    for row in side["assets"]:
        read_bundle(folder / row["bundle"])


def test_each_distinct_asset_runs_once(workspace):
    marker = Path("ran.txt").resolve()
    Path("programs/counted.gw.py").write_text(
        f"from pathlib import Path\nfrom greenware import Asset, box\n\nPARAMS = {{'size': 0.5}}\n"
        f"Path({str(marker)!r}).open('a').write('ran\\n')\n\n\ndef build(p):\n    a = Asset('counted')\n"
        "    a.part(box(p.size, p.size, p.size), group='body', material='wood')\n    return a\n", encoding="utf-8")
    Path("programs/many.scene.gw.py").write_text(
        "from greenware import Scene\n\n\ndef build(p):\n    scene = Scene('many')\n    c = scene.asset('counted.gw.py')\n"
        "    for i in range(30):\n        scene.place(c, at=(i, 0, 0), params={'size': 1.0 if i % 3 else 0.5})\n"
        "    return scene\n", encoding="utf-8")
    answer = good(tw.sdk("build", program="programs/many.scene.gw.py"))
    assert marker.read_text(encoding="utf-8").split() == ["ran", "ran"]
    assert [a["placed"] for a in answer["assets"]] == [10, 20]
    totals = json.loads(Path("out/many/many.scene.gw.json").read_bytes())["totals"]
    assert totals["triangles_stored"] * 15 == totals["triangles"]


# Refusals -----------------------------------------------------------------------------------------------------------

def test_an_asset_that_fails_to_build_fails_the_scene_and_is_named(street):
    lamp = Path("programs/street_lamp.gw.py")
    lamp.write_text(lamp.read_text(encoding="utf-8").replace("    return a", "    a.targets(triangles={0: 10})\n    return a"),
                    encoding="utf-8")
    for route in ("sdk", "cli", "mcp"):
        error = getattr(tw, route)("build", program=SCENE)["error"]
        assert error["code"] == "TARGET_FAILED" and error["message"].startswith("street_lamp.gw.py"), error
        assert "targets" in error["next"], error
    assert not Path("out").exists()  # nothing is written


def test_a_file_the_scene_reads_where_its_bundle_keeps_its_own_is_refused(street):
    Path("programs/assets/road").mkdir(parents=True)
    Path("programs/assets/road/notes.txt").write_text("x", encoding="utf-8")
    scene = Path(SCENE)
    scene.write_text("# /// script\n# [tool.greenware]\n# inputs = [\"assets/road/notes.txt\"]\n# ///\n"
                     + scene.read_text(encoding="utf-8"), encoding="utf-8")
    error = tw.sdk("build", program=SCENE)["error"]
    assert error["code"] == "BUNDLE_FILE_CONFLICT" and "assets/road/notes.txt" in error["message"], error
    assert "rename" in error["next"] and not Path("out").exists()


def test_an_operation_on_a_bundle_names_the_scenes_assets(street):
    good(tw.sdk("build", program=SCENE))
    answer = good(tw.sdk("measure", bundle=str(FOLDER)))
    assert answer["scene"] == "market_street" and len(answer["placements"]) == 21, answer
    assert [a["bundle"] for a in answer["assets"]] == ["assets/road", "assets/house", "assets/street_lamp"]
    assert "error" not in tw.sdk("measure", bundle=str(FOLDER / "assets/house"))


def test_a_scene_folder_from_elsewhere_is_not_run_without_trust(street, tmp_path, monkeypatch):
    good(tw.sdk("build", program=SCENE))
    shutil.copytree(FOLDER, "programs/got")
    monkeypatch.setenv("GREENWARE_BUILT_LIST", str(tmp_path / "nothing-built-here.txt"))
    error = tw.sdk("build", program="programs/got/market_street.scene.gw.py", out="again")["error"]
    assert error["code"] == "UNTRUSTED_PROGRAM" and "trust=True" in error["next"], error
    again = good(tw.sdk("build", program="programs/got/market_street.scene.gw.py", out="again", trust=True))
    assert again["fingerprint"] == PINNED_FINGERPRINT


def test_a_file_of_someone_elses_where_the_scene_writes_its_own_refuses_before_anything_is_written(street):
    FOLDER.mkdir(parents=True)
    (FOLDER / "kit.py").write_text("# someone's own\n", encoding="utf-8")
    error = tw.sdk("build", program=SCENE)["error"]
    assert error["code"] == "BUNDLE_FILE_CONFLICT" and "kit.py" in error["message"], error
    assert "another out folder" in error["next"]
    assert [p.name for p in FOLDER.iterdir()] == ["kit.py"]  # no asset's bundle either



def test_the_answer_gives_the_totals_and_each_assets_folder(street):
    answer = good(tw.three_ways("build", program=SCENE))
    side = sidecar()
    assert answer["totals"] == side["totals"] == {"draw_calls": 29, "triangles": 3740, "triangles_stored": 348}
    assert [a["bundle"] for a in answer["assets"]] == [a["bundle"] for a in side["assets"]]


def test_check_of_a_scenes_asset_works_as_the_scenes_refusal_says(street):
    good(tw.sdk("build", program=SCENE))
    answer = good(tw.sdk("check", bundle=str(FOLDER)))
    assert answer["ok"] is True, answer
    assert [a["bundle"] for a in answer["assets"]] == ["assets/road", "assets/house", "assets/street_lamp"]
    lamp = str(FOLDER / "assets/street_lamp")
    assert good(tw.sdk("check", bundle=lamp, trust=True))["ok"] is True  # the second form, as it says
    good(tw.sdk("build", program="programs/street_lamp.gw.py"))  # the first form, as it says
    assert good(tw.sdk("check", bundle=lamp))["ok"] is True


EQUAL = '''from greenware import Scene


def build(p):
    scene = Scene("equal")
    box = scene.asset("unit.gw.py")
    scene.place(box)
    scene.place(box, at=(1, 0, 0), params={"a": 1})
    scene.place(box, at=(2, 0, 0), params={"a": 1.0, "sizes": (0.5, 0.25)})
    scene.place(box, at=(3, 0, 0), params={"a": True})
    return scene
'''
UNIT = '''from greenware import Asset, box

PARAMS = {"a": 1.0, "sizes": [0.5, 0.25]}


def build(p):
    a = Asset("unit")
    a.part(box(p.sizes[0], p.sizes[1], 0.1 * (2 if p.a is True else 1)), group="body", material="wood")
    return a
'''


def test_parameters_equal_as_values_are_one_asset(workspace):
    """1 and 1.0 are one value, and so are a tuple and a list of the same values; True is not 1."""
    Path("programs/unit.gw.py").write_text(UNIT, encoding="utf-8")
    Path("programs/equal.scene.gw.py").write_text(EQUAL, encoding="utf-8")
    answer = good(tw.three_ways("build", program="programs/equal.scene.gw.py"))
    assert [(a["placed"], a["bundle"]) for a in answer["assets"]] == [(3, "assets/unit"), (1, "assets/unit.2")]
    side = json.loads(Path("out/equal/equal.scene.gw.json").read_bytes())
    assert side["assets"][0]["params"] == {"a": 1.0, "sizes": [0.5, 0.25]}
    assert [p["asset"] for p in side["placements"]] == [0, 0, 0, 1]


def test_a_build_that_cannot_finish_leaves_the_earlier_scene_as_it_was(street, monkeypatch):
    good(tw.sdk("build", program=SCENE))
    held = tree(FOLDER)
    text = Path(SCENE).read_text(encoding="utf-8").replace('"spacing": 8.0', '"spacing": 9.0')
    Path(SCENE).write_text(text, encoding="utf-8", newline="\n")
    from greenware.bundle import storage

    replace = storage._replace

    def held_open(source, destination):  # Windows will not move a file another program has open
        if Path(source).name == "street_lamp.glb" and "greenware-publish" not in str(source):
            raise PermissionError(32, "in use")
        return replace(source, destination)

    monkeypatch.setattr(storage, "_replace", held_open)
    error = tw.sdk("build", program=SCENE)["error"]
    assert error["code"] == "BUNDLE_WRITE_FAILED" and "another out folder" in error["next"], error
    monkeypatch.setattr(storage, "_replace", replace)
    assert tree(FOLDER) == held
    assert good(tw.sdk("build", program=SCENE))["placements"] == 21  # and the next build lands whole


def test_an_asset_a_rebuild_no_longer_places_is_taken_out_and_what_was_not_written_stays(street):
    good(tw.sdk("build", program=SCENE))
    (FOLDER / "assets/street_lamp/notes.txt").write_text("mine\n", encoding="utf-8")
    text = Path(SCENE).read_text(encoding="utf-8").replace('"lamps": 12', '"lamps": 0')
    Path(SCENE).write_text(text, encoding="utf-8", newline="\n")
    answer = good(tw.sdk("build", program=SCENE))
    assert [a["asset"] for a in answer["assets"]] == ["road", "house"]
    assert sorted(p.name for p in (FOLDER / "assets").iterdir()) == ["house", "road", "street_lamp"]
    assert [p.name for p in (FOLDER / "assets/street_lamp").iterdir()] == ["notes.txt"]
    text = Path(SCENE).read_text(encoding="utf-8").replace('"houses": 8', '"houses": 0')
    Path(SCENE).write_text(text, encoding="utf-8", newline="\n")
    good(tw.sdk("build", program=SCENE))
    assert sorted(p.name for p in (FOLDER / "assets").iterdir()) == ["road", "street_lamp"]  # a folder left empty goes


# The confirmation of 12 December 2026 ---------------------------------------------------------------------------

def test_a_rebuild_says_what_it_kept_in_an_asset_folder_it_no_longer_places(street):
    good(tw.sdk("build", program=SCENE))
    lamp = FOLDER / "assets/street_lamp"
    (lamp / "notes.txt").write_text("mine\n", encoding="utf-8")
    (lamp / "street_lamp.gw.json").write_bytes((lamp / "street_lamp.gw.json").read_bytes() + b" ")
    text = Path(SCENE).read_text(encoding="utf-8").replace('"lamps": 12', '"lamps": 0')
    Path(SCENE).write_text(text, encoding="utf-8", newline="\n")
    answer = good(tw.three_ways("build", program=SCENE))
    kept = [w for w in answer["warnings"] if "assets/street_lamp" in w]
    assert len(kept) == 1 and "assets/street_lamp/notes.txt" in kept[0], answer["warnings"]
    assert "assets/street_lamp/street_lamp.gw.json" in kept[0], kept
    assert sorted(p.name for p in lamp.iterdir()) == ["notes.txt", "street_lamp.gw.json"]


def test_a_half_written_asset_folder_of_a_scene_says_to_build_the_scene_again(street):
    good(tw.sdk("build", program=SCENE))
    (FOLDER / "assets/road/road.glb").unlink()  # as a build stopped half way leaves it
    for op in ("measure", "check"):
        error = tw.sdk(op, bundle=str(FOLDER / "assets/road"))["error"]
        assert "build the scene again" in error["next"] and "market_street.scene.gw.py" in error["next"], error
    good(tw.sdk("build", program=SCENE))  # the step, followed
    assert "error" not in tw.sdk("measure", bundle=str(FOLDER / "assets/road"))


def test_a_missed_target_says_the_scene_is_unchanged_and_how_to_look_at_the_miss(street):
    lamp = Path("programs/street_lamp.gw.py")
    lamp.write_text(lamp.read_text(encoding="utf-8").replace("    return a", "    a.targets(triangles={0: 10})\n    return a"),
                    encoding="utf-8")
    error = tw.sdk("build", program=SCENE)["error"]
    assert error["code"] == "TARGET_FAILED" and "the scene's folder is as it was" in error["message"], error
    assert "build street_lamp.gw.py on its own" in error["next"] and "out/street_lamp.failed/" in error["next"], error
    assert tw.sdk("build", program=str(lamp))["error"]["code"] == "TARGET_FAILED"  # the step, followed
    assert Path("out/street_lamp.failed/street_lamp.glb").is_file() and not FOLDER.exists()


# MS-15's limits ---------------------------------------------------------------------------------------------------

def test_a_scenes_answer_at_its_largest_keeps_within_the_reports_limit_and_counts_what_it_cut():
    """Every answer is held to a limit (MS-15): a scene's build answer to REPORT_CHARS, as an asset's. Its rows of
    assets are cut at ASSETS_CHARS (MS-01's share), its warnings at WARNINGS_CHARS (the build's), each with a count."""
    from greenware.measure.report import REPORT_CHARS
    from greenware.ops.scene import SceneAssetReport, SceneResult
    from greenware.record.limits import LIMITS

    n = LIMITS["scene_assets"]
    long = "a" * 64
    rows = [SceneAssetReport(asset=long, program=f"{'p' * 180}/{long}.gw.py", source="0" * 64,
                             bundle=f"assets/{long}.{i}", parts=10_000, placed=10_000) for i in range(n)]
    answer = SceneResult(
        scene=long, fingerprint="0" * 64, source="0" * 64, recipe_id="0" * 64, assets=rows, placements=10_000,
        totals={"draw_calls": 10 ** 9, "triangles": 10 ** 12, "triangles_stored": 10 ** 12},
        targets={"draw_calls": 10 ** 9, "triangles": 10 ** 9}, bundle="o" * 240, files=["x" * 90] * 5,
        warnings=[f"assets/{long}.{i} is no longer placed: " + "w" * 900 for i in range(n)],
        timing_s={k: 99999.99 for k in ("program", "assets", "writing", "total")}).within()
    text = answer.model_dump_json()
    assert len(text) <= REPORT_CHARS, len(text)
    assert answer.assets_not_shown == n - len(answer.assets) > 0
    assert answer.warnings_not_shown == n - len(answer.warnings) > 0
