"""Detailed materials from the author to every level. Linear maps retain independent controls."""
from copy import deepcopy
from dataclasses import replace
from hashlib import sha256

import numpy as np
import pytest

from greenware import Asset
from greenware.bundle.glb import doc_material_identities
from greenware.bundle.read import read_bundle
from greenware.matrix.compare import expected_materials
from helpers.three_ways import sdk, three_ways

NORMAL = np.full((2, 3, 3), (128, 128, 255), dtype=np.uint8)
ORM = np.full((2, 3, 3), (200, 160, 20), dtype=np.uint8)


def test_shared_red_channel_costs_no_second_image():
    a = Asset("tile")
    a.material("stone", normal_map=NORMAL, mr_map=ORM, occlusion_map=ORM)
    b = Asset("tile")
    b.material("stone", normal_map=NORMAL, mr_map=ORM)
    assert a.binary_bytes() == b.binary_bytes()
    m = a.to_record(source="0" * 64, params={})["materials"]["stone"]
    assert m["mr_map"] == m["occlusion_map"]
    assert m["normal_map"] != m["mr_map"]


@pytest.mark.parametrize("options,why", [
    ({"normal_scale": .3}, "normal_map"),
    ({"occlusion_strength": .2}, "occlusion_map"),
    ({"normal_map": NORMAL, "normal_scale": True}, "normal_scale"),
    ({"normal_map": NORMAL, "normal_scale": -1}, "normal_scale"),
    ({"normal_map": NORMAL, "normal_scale": float("nan")}, "normal_scale"),
    ({"normal_map": NORMAL, "normal_scale": float("inf")}, "normal_scale"),
    ({"occlusion_map": ORM, "occlusion_strength": 1.4}, "occlusion_strength"),
    ({"occlusion_map": ORM, "occlusion_strength": -.01}, "occlusion_strength"),
    ({"occlusion_map": ORM, "occlusion_strength": False}, "occlusion_strength"),
    ({"normal_map": NORMAL, "occlusion_map": b"broken"}, "occlusion_map"),
    ({"normal_map": np.zeros((8, 8), dtype=np.uint8)}, "normal_map"),
])
def test_detail_maps_fail_before_mutating_the_material_or_binary(options, why):
    a = Asset("beam")
    a.material("keep", base_map=ORM)
    before = a.binary_bytes()
    with pytest.raises(ValueError, match=why):
        a.material("oak", base_map=NORMAL, **options)
    assert a.binary_bytes() == before
    assert a.material("oak") == "oak"


PROGRAM = """
import numpy as np
from greenware import Asset, mesh, drop, simplify

def build(p):
    a = Asset("tile")
    n = np.full((6, 8, 3), (128, 128, 255), dtype=np.uint8)
    n[::2] = (192, 128, 237)
    orm = np.full_like(n, (167, 165, 25))
    a.material("tile", mr_map=orm, occlusion_map=orm, occlusion_strength=.45, normal_map=n, normal_scale=.6)
    root = a.bone("base")
    a.bone("end", on=root, at=(.06,0,0))
    # Two upward-facing triangles with two shared vertices and opposite UV orientation.
    a.part(mesh([[0,0,0],[.1,0,0],[.1,.1,0],[0,.1,0]],[[0,1,2],[0,2,3]],
                uv0=[[0,0],[1,0],[1,1],[1,0]], normals=[[0,0,1]]*4,
                colors=[[.4,.6,.8]]*4, weights={"base":[1,0,0,1], "end":[0,1,1,0]}),
           on=root, group="tile", material="tile")
    # A second, removable contact keeps both wholly mirrored triangles intact.
    a.part(mesh([[0,0,.1],[.1,0,.1],[0,.1,.1]], [[0,1,2]], weights={"base":[1,1,1]}),
           on=root, group="trim", material="thread")
    a.levels(2, trim=drop(1), tile=simplify(.75))
    return a
"""


def test_mirrored_packed_skinned_tile_round_trips(workspace):
    (workspace / "tile.gw.py").write_text(PROGRAM, encoding="utf-8")
    result = three_ways("build", program="tile.gw.py")
    assert "bundle" in result, result
    b = read_bundle(workspace / result["bundle"])
    assert len(b.levels) == 2
    for doc, prims in b.levels:
        p = next(p for p in prims if p.material == "tile")
        m = next(m for m in doc["materials"] if m["name"] == "tile")
        assert len(doc["images"]) == 2
        assert m["pbrMetallicRoughness"]["metallicRoughnessTexture"]["index"] == m["occlusionTexture"]["index"]
        assert p.normal_image and p.normal_image != p.mr_image == p.occlusion_image
        assert m["normalTexture"]["scale"] == .6 and m["occlusionTexture"]["strength"] == .45
        assert p.tangents.shape == (6, 4)
        np.testing.assert_allclose(np.linalg.norm(p.tangents[:, :3], axis=1), 1., atol=1e-6)
        np.testing.assert_allclose((p.tangents[:, :3] * p.normals).sum(1), 0., atol=1e-6)
        np.testing.assert_array_equal(p.tangents[p.indices, 3], [[-1,-1,-1],[1,1,1]])
        assert np.all(p.joints[:, 0] == (p.positions[:, 0] > .05))
        assert p.colors.shape == (6, 4) and all(len(v) == 6 for v in p.uv_sets.values())
        assert b.sidecar["materials"]["tile"]["normal_map_sha256"] == sha256(p.normal_image).hexdigest()
        assert b.sidecar["materials"]["tile"]["occlusion_map_sha256"] == sha256(p.mr_image).hexdigest()
        for key in ("normal_image", "occlusion_image"):
            changed = replace(p, **{key: b"different"})
            assert doc_material_identities(doc, [changed]) != doc_material_identities(doc, [p])
    expected = expected_materials(b)["tile"]
    assert expected["normal_map_size"] == expected["occlusion_map_size"] == [8, 6]
    assert expected["normal_scale"] == .6 and expected["occlusion_strength"] == .45
    assert sdk("check", bundle=result["bundle"])["ok"]


def test_untrusted_records_and_atlases_reject_a_grayscale_normal_png():
    from io import BytesIO
    import json
    from PIL import Image
    from greenware import box
    from greenware.errors import GreenwareError
    from greenware.record.received import validate

    out = BytesIO()
    Image.new("L", (2, 3), 220).save(out, "PNG")
    gray = out.getvalue()
    a = Asset("panel")
    with pytest.raises(ValueError, match="normal_map"):
        a.material("panel", normal_map=gray)
    with pytest.raises(ValueError, match="normal_map"):
        a.atlas("panel", {"face": gray}, normal_maps={"face": gray})
    assert not a.binary_bytes()
    a.material("panel", occlusion_map=gray)
    a.part(box(.2, .1, .1), group="plate", material="panel")
    data = a.to_record(source="0" * 64, params={})
    validate(json.dumps(data), a.binary_bytes())
    mat = data["materials"]["panel"]
    mat["normal_map"] = mat.pop("occlusion_map")
    mat.pop("occlusion_strength", None)
    with pytest.raises(GreenwareError, match="normal_map"):
        validate(json.dumps(data), a.binary_bytes())


def test_empty_region_is_neutral_in_normal_and_packed_maps():
    from greenware.author.atlas import pack_maps

    base = {"long": ORM, "high": np.tile(ORM, (4, 1, 1))}
    n = {k: v * 0 + [210, 130, 214] for k, v in base.items()}
    n = {k: v.astype(np.uint8) for k, v in n.items()}
    for copy in (False, True):
        plan, _, mr, normal, ao = pack_maps(base, gutter=2, replace=None, mr_maps=base, normal_maps=n,
                                           occlusion_maps=deepcopy(base) if copy else base)
        keep = np.ones(tuple(reversed(plan["size"])), dtype=bool)
        for x, y, w, h in plan["regions"].values():
            keep[y-2:y+h+2, x-2:x+w+2] = False
        assert np.any(keep)
        assert np.all(np.asarray(normal)[keep] == [128, 128, 255, 255])
        assert np.all(np.asarray(ao)[keep, 0] == 255)
        np.testing.assert_array_equal(mr, ao)


def test_atlas_copies_in_a_scene_reuse_all_three_distinct_map_bytes(workspace):
    from greenware.bundle.read import parse_glb
    from greenware.bundle.scene import scene_glb
    from greenware.ops.sbox import _material
    from io import BytesIO
    from PIL import Image

    program = """
import numpy as np
from greenware import Asset, box

def build(p):
    a = Asset("bill")
    def fill(rgb):
        return {"large": np.full((8,8,3), rgb, np.uint8)}
    orm = fill((175,220,56))
    a.atlas("poster", fill((215,120,31)), normal_maps=fill((128,204,230)),
            normal_scale=.5, occlusion_maps=orm, mr_maps=orm, occlusion_strength=.25)
    a.part(box(.3,.1,.5), group="paper", material="poster", region="large")
    return a
"""
    result = sdk("build", program="bill.gw.py", text=program)
    assert "bundle" in result, result
    path = workspace / result["bundle"]
    raw = (path / "bill.glb").read_bytes()
    placements = [(i, [i, 0, 0], [0, 0, 0]) for i in range(2)]
    _, pack = scene_glb("boards", [raw, raw], placements, ["one", "two"], atlases=[{"poster"}] * 2)
    doc, _ = parse_glb(pack({}))
    assert len(doc["images"]) == 3 and len(doc["materials"]) == 1
    mat = doc["materials"][0]
    assert sorted({mat["normalTexture"]["index"], mat["occlusionTexture"]["index"],
                   mat["pbrMetallicRoughness"]["baseColorTexture"]["index"]}) == [0, 1, 2]
    b = read_bundle(path)
    native, (prim,) = b.levels[0]
    files = _material("set", "focus", native["materials"][0], prim, set())
    with Image.open(BytesIO(files["focus_ao.png"])) as ao, Image.open(BytesIO(files["focus_normal.png"])) as n:
        assert ao.getpixel((6, 6)) == 235
        direction = np.array([.5, 76.5, 205.])
        np.testing.assert_allclose(np.array(n.getpixel((6, 6))) / 127.5 - 1.,
                                   direction / np.linalg.norm(direction), atol=.005)
    assert b'\tTextureAmbientOcclusion "set/focus_ao.png"' in files["focus.vmat"]
    assert b'\tTextureNormal "set/focus_normal.png"' in files["focus.vmat"]


def test_matrix_reports_a_stale_map_after_removal(workspace):
    from greenware.matrix.compare import compare_materials

    program = PROGRAM.replace("mr_map=orm, occlusion_map=orm, occlusion_strength=.45, normal_map=n, normal_scale=.6",
                              "mr_map=orm")
    result = sdk("build", program="tile.gw.py", text=program)
    bundle = read_bundle(workspace / result["bundle"])
    materials = expected_materials(bundle)
    assert not compare_materials({"materials": materials}, bundle)[0]
    materials["tile"].update(normal_map=True, occlusion_map=True)
    errors, _ = compare_materials({"materials": materials}, bundle)
    assert any("unexpected normal_map" in e for e in errors)
    assert any("unexpected occlusion_map" in e for e in errors)
