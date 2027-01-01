"""A web copy can leave out the UV sets that no map of a material reads. It does so only when asked."""
from io import BytesIO
import json
from pathlib import Path

import numpy as np
import pytest
from PIL import Image

from greenware.bundle.read import accessor, parse_glb
from greenware.bundle.runtime import pack_glb
from greenware.errors import GreenwareError
from greenware.optimize import optimize
from greenware.optimize.glb import encode
from test_compressed_export import model
from test_save import tree

SETS = ("TEXCOORD_0", "TEXCOORD_1", "TEXCOORD_2")
ROLES = {"baseColorTexture": "pbr", "metallicRoughnessTexture": "pbr", "normalTexture": "own",
         "occlusionTexture": "own", "emissiveTexture": "own"}


def material(name, **maps):
    """One material whose maps read the UV sets given: material("m", normalTexture=1)."""
    made = {"name": name, "pbrMetallicRoughness": {"baseColorFactor": [.2, .4, .6, 1.]}}
    for key, at in maps.items():
        place = made["pbrMetallicRoughness"] if ROLES[key] == "pbr" else made
        place[key] = {"index": 0, **({"texCoord": at} if at else {})}
    return made


def triangles(*materials, shared_uv=False):
    """A GLB with one triangle for each material, three UV sets on each, and one small picture."""
    views, accessors, stream = [], [], bytearray()

    def view(raw, **more):
        views.append({"buffer": 0, "byteOffset": len(stream), "byteLength": len(raw), **more})
        stream.extend(raw + bytes(-len(raw) % 4))
        return len(views) - 1

    def add(values, kind, component):
        raw = np.ascontiguousarray(values)
        row = {"bufferView": view(raw.tobytes(), target=34963 if kind == "SCALAR" else 34962),
               "componentType": component, "count": len(raw), "type": kind}
        accessors.append(row)
        return len(accessors) - 1

    picture = BytesIO()
    Image.fromarray(np.arange(48, dtype="u1").reshape(4, 4, 3)).save(picture, "PNG")
    rows, first = [], None
    for k in range(len(materials)):
        uv = [add(np.array([[0, 0], [1, 0], [0, 1]], "<f4") * (s + 1) + k, "VEC2", 5126) for s in range(3)]
        first = uv[0] if first is None else first
        if shared_uv:
            uv[0] = first
        rows.append({"attributes": {"POSITION": add(np.eye(3, dtype="<f4") + k, "VEC3", 5126),
                                    "NORMAL": add(np.tile(np.array([0, 0, 1], "<f4"), (3, 1)), "VEC3", 5126),
                                    **dict(zip(SETS, uv))},
                     "indices": add(np.arange(3, dtype="<u2"), "SCALAR", 5123), "material": k})
    doc = {"asset": {"version": "2.0"}, "scene": 0, "scenes": [{"nodes": [0]}], "nodes": [{"mesh": 0}],
           "meshes": [{"primitives": rows}], "materials": list(materials)}
    if "Texture" in json.dumps(materials):
        doc |= {"images": [{"bufferView": view(picture.getvalue()), "mimeType": "image/png"}],
                "samplers": [{}], "textures": [{"source": 0, "sampler": 0}]}
    doc |= {"accessors": accessors, "bufferViews": views, "buffers": [{"byteLength": len(stream)}]}
    return pack_glb(doc, bytes(stream))


def shrunk(raw, **options):
    data, report = encode(raw, profile="exact", compress=False, omit_test=False, **options)
    doc, binary = parse_glb(data)
    return doc, binary, report


def sets(primitive):
    return [name for name in SETS if name in primitive["attributes"]]


def test_every_set_stays_unless_asked():
    raw = triangles(material("plain"), material("printed", baseColorTexture=0))
    doc, binary, report = shrunk(raw)
    assert [sets(p) for p in doc["meshes"][0]["primitives"]] == [list(SETS)] * 2
    assert "omitted_uvs" not in report  # the report of an ordinary copy is as it was
    asked = encode(raw, profile="exact", compress=False, omit_test=False, omit_unused_uvs=False)
    assert asked == encode(raw, profile="exact", compress=False, omit_test=False)


def test_each_primitive_keeps_what_its_own_material_reads():
    raw = triangles(material("plain"), material("printed", baseColorTexture=0))
    before, old = parse_glb(raw)
    doc, binary, report = shrunk(raw, omit_unused_uvs=True)
    plain, printed = doc["meshes"][0]["primitives"]
    assert sets(plain) == [] and sets(printed) == ["TEXCOORD_0"]
    assert report["omitted_uvs"] == {"TEXCOORD_0": 1, "TEXCOORD_1": 2, "TEXCOORD_2": 2}
    assert report["triangles"] == 2
    # Nothing that stays has changed, and the bytes of what went are gone: 5 sets of 3 corners of 8 bytes.
    for a, b in zip(before["meshes"][0]["primitives"], (plain, printed)):
        for name, at in {**b["attributes"], "indices": b["indices"]}.items():
            source = a["indices"] if name == "indices" else a["attributes"][name]
            assert accessor(doc, binary, at).tobytes() == accessor(before, old, source).tobytes(), name
    used = [a["bufferView"] for a in doc["accessors"]]
    assert sum(doc["bufferViews"][i]["byteLength"] for i in used) == sum(
        before["bufferViews"][a["bufferView"]]["byteLength"] for a in before["accessors"]) - 5 * 24


@pytest.mark.parametrize("role", ROLES)
def test_any_kind_of_map_keeps_its_set(role):
    doc, _, _ = shrunk(triangles(material("one", **{role: 0})), omit_unused_uvs=True)
    assert sets(doc["meshes"][0]["primitives"][0]) == ["TEXCOORD_0"]


def test_a_map_on_a_later_set_keeps_those_before_it():
    """glTF numbers the sets from 0 without a gap, so set 0 has to stay when only set 1 is read."""
    doc, _, report = shrunk(triangles(material("one", occlusionTexture=1)), omit_unused_uvs=True)
    assert sets(doc["meshes"][0]["primitives"][0]) == ["TEXCOORD_0", "TEXCOORD_1"]
    assert report["omitted_uvs"] == {"TEXCOORD_2": 1}


def test_a_set_two_primitives_share_stays_for_the_one_that_reads_it():
    raw = triangles(material("plain"), material("printed", baseColorTexture=0), shared_uv=True)
    doc, binary, _ = shrunk(raw, omit_unused_uvs=True)
    plain, printed = doc["meshes"][0]["primitives"]
    assert sets(plain) == [] and sets(printed) == ["TEXCOORD_0"]
    np.testing.assert_array_equal(accessor(doc, binary, printed["attributes"]["TEXCOORD_0"]), [[0, 0], [1, 0], [0, 1]])


def test_a_primitive_without_a_material_reads_none():
    doc, binary = parse_glb(triangles(material("plain"), material("printed", baseColorTexture=0)))
    del doc["meshes"][0]["primitives"][0]["material"]
    made, _, _ = shrunk(pack_glb(doc, binary), omit_unused_uvs=True)
    assert [sets(p) for p in made["meshes"][0]["primitives"]] == [[], ["TEXCOORD_0"]]


def test_a_built_asset_gets_smaller_and_keeps_its_maps(workspace):
    from greenware.optimize.__main__ import main

    source = Path(model("uv_shelter"))
    before = tree(source)
    options = dict(bundle=source, profile="exact", meshopt=False, omit_test=True)
    usual = optimize(out="usual", **options)
    less = optimize(out="less", omit_unused_uvs=True, **options)
    assert main(["--bundle", str(source), "--out", "typed", "--profile", "exact", "--no-meshopt", "--omit-test",
                 "--omit-unused-uvs", "--json"]) == 0
    assert tree("typed") == tree("less") and tree(source) == before
    assert "omitted_uvs" not in usual and set(less["omitted_uvs"]) >= {"TEXCOORD_1"}
    assert less["output_bytes"] < usual["output_bytes"] and less["images"] == usual["images"]
    (a, x), (b, y) = (parse_glb(Path(out, "uv_shelter.glb").read_bytes()) for out in ("usual", "less"))
    for old, new in zip([p for m in a["meshes"] for p in m["primitives"]],
                        [p for m in b["meshes"] for p in m["primitives"]], strict=True):
        mapped = "Texture" in json.dumps(b["materials"][new["material"]])
        gone = {n for n in old["attributes"] if n.startswith("TEXCOORD_") and not (mapped and n == "TEXCOORD_0")}
        assert set(new["attributes"]) == set(old["attributes"]) - gone
        for name, at in new["attributes"].items():
            assert accessor(b, y, at).tobytes() == accessor(a, x, old["attributes"][name]).tobytes(), name


@pytest.mark.parametrize("value", [1, None, "yes"])
def test_the_switch_is_true_or_false(workspace, value):
    with pytest.raises(GreenwareError, match="options are invalid"):
        optimize(bundle="out/none", out="web", omit_unused_uvs=value)
    assert not Path("web").exists()
