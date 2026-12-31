"""Material detail across slot order, revisions and native storage."""
from __future__ import annotations

import copy
import hashlib
import json
import os
from pathlib import Path
import runpy
import subprocess
import sys
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import pytest

ROOT = Path(__file__).resolve().parents[1]
IMPORTERS = ROOT / "importers"
PACKAGES = ["shared", "greenware-blender/greenware_blender", "greenware-unreal/greenware_unreal"]
TILE = """
import numpy as np
from greenware import Asset, box


def build(p):
    a = Asset("panel")
    normal = np.full((4, 8, 3), (80, 140, 245), dtype=np.uint8)
    orm = np.full((8, 4, 3), (128, 96, 32), dtype=np.uint8)
    a.material("ceramic", base_color=(.2,.3,.4), normal_map=normal, normal_scale=.41,
               mr_map=orm, occlusion_map=orm, occlusion_strength=.73)
    a.part(box(.4,.08,.25), group="panel", material="ceramic")
    return a
"""


@pytest.fixture(scope="module")
def panel(tmp_path_factory):
    from greenware.ops.build import build

    root = tmp_path_factory.mktemp("detail")
    (root / "panel.gw.py").write_text(TILE, encoding="utf-8")
    here = os.getcwd()
    os.chdir(root)
    try:
        made = build("panel.gw.py")
    finally:
        os.chdir(here)
    return root / made.bundle


@pytest.mark.parametrize("helper", PACKAGES)
@pytest.mark.parametrize("name,control", [("normalTexture", "scale"), ("occlusionTexture", "strength")])
def test_look_key_follows_pixels_and_controls_across_slot_order(panel, helper, name, control):
    key = runpy.run_path(str(IMPORTERS / helper / "greenware_roles.py"))["look_key"]
    read_glb = runpy.run_path(str(IMPORTERS / helper / "greenware_glb.py"))["read_glb"]
    glb = read_glb((panel / "panel.glb").read_bytes())
    info = glb.json["materials"][0][name]
    role = {name: dict(info), "name": "one", "extras": {"greenware_role": "ceramic"}}
    before = copy.deepcopy(role)
    expected = key(glb, role)
    assert role == before
    reordered = copy.deepcopy(glb)
    textures = reordered.json["textures"]
    i = info["index"]
    j = next(k for k,t in enumerate(textures) if t["source"] != textures[i]["source"])
    textures[i], textures[j] = textures[j], textures[i]
    assert key(reordered, {name: {**info, "index": j}, "name": "two"}) == expected
    assert key(reordered, role) != expected
    assert key(glb, {name: {**info, control: 0.0}}) != expected
    image = glb.json["images"][glb.json["textures"][i]["source"]]
    view = glb.json["bufferViews"][image["bufferView"]]
    start = view.get("byteOffset", 0)
    raw = glb.bin[start:start + view["byteLength"]]
    digest = hashlib.sha256(raw).hexdigest()
    canonical = {name: {**info, "index": digest}, "pbrMetallicRoughness": {}}
    assert expected == hashlib.sha256(json.dumps(canonical, sort_keys=True).encode()).hexdigest()


def test_no_detail_keeps_preexisting_look_key():
    key = runpy.run_path(str(IMPORTERS / "shared/greenware_roles.py"))["look_key"]
    pbr = {"metallicFactor": 0.5, "roughnessFactor": 0.25}
    data = json.dumps({"pbrMetallicRoughness": pbr}, sort_keys=True).encode()
    assert key(None, {"name": "clay", "pbrMetallicRoughness": pbr}) == hashlib.sha256(data).hexdigest()


@pytest.fixture
def ue_editor(monkeypatch):
    """Exercise failure paths in the actual importer without modifying a project."""
    monkeypatch.syspath_prepend(str(IMPORTERS / "greenware-unreal"))
    engine = MagicMock()
    with patch.dict(sys.modules, {"unreal": engine}):
        from greenware_unreal import importer

        monkeypatch.setattr(importer, "unreal", engine)
        yield importer, engine.EditorAssetLibrary


@pytest.mark.parametrize("normal,setting,value", [
    (True, "flip_green_channel", False),
    (True, "compression_settings", "TC_BC7"),
    (False, "compression_settings", "TC_BC7"),
    (False, "srgb", True),
])
def test_existing_detail_texture_cannot_be_reset(ue_editor, panel, normal, setting, value):
    importer, library = ue_editor
    read_glb = runpy.run_path(str(IMPORTERS / "shared/greenware_glb.py"))["read_glb"]
    glb = read_glb((panel / "panel.glb").read_bytes())
    info = glb.json["materials"][0]["normalTexture" if normal else "occlusionTexture"]
    library.does_asset_exist.return_value = True
    tex = library.load_asset.return_value
    modes = importer.unreal.TextureCompressionSettings
    attrs = {"compression_settings": modes.TC_NORMALMAP if normal else modes.TC_MASKS,
             "srgb": False, "flip_green_channel": normal}
    tex.get_editor_property.side_effect = attrs.__getitem__
    assert importer._embedded_texture(glb, info, srgb=False, normal=normal) is tex
    attrs[setting] = value
    with pytest.raises(ValueError, match="linear"):
        importer._embedded_texture(glb, info, srgb=False, normal=normal)
    tex.set_editor_property.assert_not_called()
    library.save_loaded_asset.assert_not_called()


@pytest.mark.parametrize("variant", [False, True])
@pytest.mark.parametrize("failure", ["bind", "save"])
def test_failed_new_role_remains_retryable(ue_editor, monkeypatch, variant, failure):
    importer, library = ue_editor
    assets = {}

    def create(name, folder, *_):
        path = f"{folder}/{name}"
        assert path not in assets
        assets[path] = SimpleNamespace(get_name=lambda: name, path=path, tags={})
        return assets[path]

    library.does_asset_exist.side_effect = assets.__contains__
    library.load_asset.side_effect = assets.__getitem__
    library.set_metadata_tag.side_effect = lambda mi, key, value: mi.tags.update({key: value})
    library.get_metadata_tag.side_effect = lambda mi, key: mi.tags.get(key, "")
    library.delete_loaded_asset.side_effect = lambda mi: assets.pop(mi.path) is mi
    library.save_loaded_asset.return_value = True
    importer.unreal.AssetToolsHelpers.get_asset_tools.return_value.create_asset.side_effect = create
    bind = MagicMock()
    monkeypatch.setattr(importer, "_apply_role_look", bind)
    if variant:
        original = importer.role_material("weave", {"pbrMetallicRoughness": {"roughnessFactor": 0.3}})
    before = dict(assets)
    bind.reset_mock()
    bind.side_effect = RuntimeError("bind failed") if failure == "bind" else None
    library.save_loaded_asset.return_value = failure != "save"
    with pytest.raises(RuntimeError, match=failure):
        importer.role_material("weave", {})
    assert assets == before
    library.delete_loaded_asset.assert_called_once()
    bind.side_effect = None
    library.save_loaded_asset.return_value = True
    made = importer.role_material("weave", {})
    assert bind.call_count == 2
    assert importer.made_by_greenware(made)
    assert importer.role_material("weave", {}) is made
    if variant:
        assert assets[original.path] is original and "/Variants/" in made.path


@pytest.mark.parametrize("mapped", [True, False])
def test_an_older_instance_with_a_normal_map_gets_a_variant(ue_editor, monkeypatch, panel, mapped):
    """Greenware 0.1.7 lit normal maps upside down in Unreal. Its instance stays with its placement, and a new
    import does not bind it."""
    importer, library = ue_editor
    helpers = runpy.run_path(str(IMPORTERS / "shared/greenware_roles.py"))
    glb = runpy.run_path(str(IMPORTERS / "shared/greenware_glb.py"))["read_glb"]((panel / "panel.glb").read_bytes())
    material = dict(glb.json["materials"][0])
    if not mapped:
        del material["normalTexture"]
    role = helpers["gltf_role"](material, "weave")
    name = "MI_" + helpers["role_material_name"](role, False)
    old = SimpleNamespace(get_name=lambda: name, tags={importer.LOOK_TAG: helpers["look_key"](glb, material),
                                                       importer.ROLE_TAG: role})
    made = SimpleNamespace(get_name=lambda: name, tags={})
    library.does_asset_exist.side_effect = lambda path: "/Variants/" not in path
    library.load_asset.return_value = old
    library.get_metadata_tag.side_effect = lambda mi, key: mi.tags.get(key, "")
    library.set_metadata_tag.side_effect = lambda mi, key, value: mi.tags.update({key: value})
    create = importer.unreal.AssetToolsHelpers.get_asset_tools.return_value.create_asset
    create.return_value = made
    monkeypatch.setattr(importer, "_apply_role_look", MagicMock())
    monkeypatch.setattr(importer, "_role_conflict", lambda *_: None)
    monkeypatch.setattr(importer, "made_by_greenware", lambda _: True)
    assert importer.role_material("weave", material, glb) is (made if mapped else old)
    assert create.called == mapped


_BLENDER = """
from pathlib import Path
import sys

import bpy
from mathutils import Vector

package, folder, phase = sys.argv[sys.argv.index("--") + 1:]
sys.path.insert(0, package)
from greenware_blender.greenware_glb import read_glb
from greenware_blender.greenware_roles import look_key
from greenware_blender.importer import _material
from greenware_blender.transaction import DataSnapshot, import_bundle
from receipt import _material_settings

glb = read_glb((Path(folder) / "panel.glb").read_bytes())
mat = glb.json["materials"][0]


def check_world_normal(material):
    # Expose the live Normal input as raw RGB. Compare to the emitted GLB
    # basis independently, so a flipped bitangent or a wrong XY scale fails.
    part = glb.primitives()[0]
    index = next(i for i, n in enumerate(part["NORMAL"]) if n[2] > .999)
    n = Vector(part["NORMAL"][index])
    tx, ty, tz, sign = part["TANGENT"][index]
    t = Vector((tx, ty, tz))
    b = n.cross(t) * sign
    rx, ry, rz = Vector((80., 140., 245.)) / 127.5 - Vector((1., 1., 1.))
    scene = bpy.context.scene
    camera = bpy.data.objects.new("reference", bpy.data.cameras.new("reference"))
    camera.data.type, camera.data.ortho_scale = "ORTHO", .08
    camera.location = (0., -1., 0.)
    camera.rotation_euler = Vector((0., 1., 0.)).to_track_quat("-Z", "Y").to_euler()
    scene.collection.objects.link(camera)
    scene.camera = camera
    scene.render.engine = "CYCLES"
    scene.cycles.device, scene.cycles.samples, scene.cycles.use_denoising = "CPU", 1, False
    scene.render.resolution_x = scene.render.resolution_y = 8
    scene.render.resolution_percentage = 100
    scene.view_settings.view_transform = "Raw"
    scene.render.dither_intensity = 0.
    image = scene.render.image_settings
    image.file_format, image.color_mode, image.color_depth = "PNG", "RGB", "16"
    tree = material.node_tree
    out = next(node for node in tree.nodes if node.type == "OUTPUT_MATERIAL" and node.is_active_output)
    bsdf = out.inputs["Surface"].links[0].from_node
    normal = bsdf.inputs["Normal"].links[0].from_socket
    encode = tree.nodes.new("ShaderNodeVectorMath")
    encode.operation = "MULTIPLY_ADD"
    encode.inputs[1].default_value = encode.inputs[2].default_value = (.5, .5, .5)
    emission = tree.nodes.new("ShaderNodeEmission")
    tree.links.new(normal, encode.inputs[0])
    tree.links.new(encode.outputs["Vector"], emission.inputs["Color"])
    tree.links.new(emission.outputs[0], out.inputs["Surface"])
    scale = next(node for node in tree.nodes if node.type == "VALUE" and node.label == "Normal Scale")
    for strength in (.28, 2.):
        if strength == 2.:
            scale.outputs[0].default_value = strength
        scene.render.filepath = str(Path(f"normal-{strength}.png").resolve())
        bpy.ops.render.render(write_still=True)
        picture = bpy.data.images.load(scene.render.filepath, check_existing=False)
        picture.colorspace_settings.name = "Non-Color"
        pixel = 4 * (4 * 8 + 4)
        actual = Vector(picture.pixels[pixel:pixel+3]) * 2. - Vector((1., 1., 1.))
        gltf = (n * rz + t * rx * strength + b * ry * strength).normalized()
        expected = Vector((gltf.x, -gltf.z, gltf.y))
        assert (actual - expected).length < .001, (strength, actual, expected)


if phase == "save":
    bpy.ops.wm.read_factory_settings(use_empty=True)
    before = DataSnapshot()
    _material("uncommitted", mat, glb=glb)
    before.discard_new()
    assert "glTF Material Output" not in bpy.data.node_groups
    collection = import_bundle(folder)
    base = next(o.data.materials[0] for o in collection.objects if o.type == "MESH")
    assert base == _material("ceramic", mat, glb=glb)
    report = _material_settings(base)
    assert report["normal_map"] and report["normal_map_size"] == [8, 4]
    assert report["occlusion_map"] and report["occlusion_map_size"] == [4, 8]
    assert report["mr_map"] and report["mr_map_size"] == [4, 8]
    assert abs(report["normal_scale"] - .41) < 1e-6
    assert abs(report["occlusion_strength"] - .73) < 1e-6
    assert not report["base_map"] and abs(report["base_color"][0] - .2) < 1e-6
    nodes = base.node_tree.nodes
    images = {n.image for n in nodes if n.type == "TEX_IMAGE"}
    assert len(images) == 2 and all(i.packed_file and i.colorspace_settings.name == "Non-Color" for i in images)
    bump = next(n for n in nodes if n.type == "NORMAL_MAP")
    bump.inputs["Strength"].default_value = .28
    assert "normal_scale" in _material_settings(base)["not_read"]
    bump.inputs["Strength"].default_value = 1.
    amount = next(n for n in nodes if n.type == "VALUE" and n.label == "Normal Scale")
    amount.outputs[0].default_value = .28
    bpy.ops.wm.save_as_mainfile(filepath=str(Path("panel.blend").resolve()))
else:
    bpy.ops.wm.open_mainfile(filepath=str(Path("panel.blend").resolve()))
    base = _material("ceramic", mat, glb=glb)
    assert base == bpy.data.materials["ceramic"]
    updated = {**mat, "normalTexture": {**mat["normalTexture"], "scale": .92}}
    revised = _material("ceramic", updated, glb=glb)
    assert revised != base
    assert abs(_material_settings(revised)["normal_scale"] - .92) < 1e-6
    assert abs(_material_settings(base)["normal_scale"] - .28) < 1e-6
    assert abs(_material_settings(base)["occlusion_strength"] - .73) < 1e-6
    override = bpy.data.materials.new("project")
    assert _material("project", mat, glb=glb) == override
    assert not override.get("greenware_role")
    old = bpy.data.materials.new("legacy")
    old["greenware_role"] = "legacy"
    assert _material("legacy", mat, glb=glb) != old
    assert not old.get("greenware_look")
    # Made by 0.1.7 for this same look, with its green turned over: kept for its placement, never used again.
    earlier = bpy.data.materials.new("earlier")
    earlier["greenware_role"], earlier["greenware_two_sided"] = "earlier", False
    earlier["greenware_look"] = look_key(glb, mat)
    fresh = _material("earlier", mat, glb=glb)
    assert fresh != earlier and fresh == _material("earlier", mat, glb=glb)
    plain = {k: v for k, v in mat.items() if k != "normalTexture"}
    earlier["greenware_look"] = look_key(glb, plain)
    assert _material("earlier", plain, glb=glb) == earlier
    tree = base.node_tree
    mix = next(n for n in tree.nodes if n.type == "MIX")
    mix.inputs["Factor"].default_value = .19
    assert abs(_material_settings(base)["occlusion_strength"] - .19) < 1e-6
    tree.links.remove(mix.inputs[7].links[0])
    assert "occlusion_map" in _material_settings(base)["not_read"]
    bump = next(n for n in tree.nodes if n.type == "NORMAL_MAP")
    bump.space = "OBJECT"
    assert "normal_scale" in _material_settings(base)["not_read"]
    bump.space = "TANGENT"
    check_world_normal(base)
"""


@pytest.mark.engine
@pytest.mark.blender
def test_blender_readback_follows_native_detail_after_edit_reopen_and_revision(tmp_path, panel):
    from greenware.matrix.engines import engine_path

    script = tmp_path / "check_material.py"
    script.write_text(_BLENDER, encoding="utf-8")
    for phase in ("save", "reopen"):
        run = subprocess.run([str(engine_path("blender")), "-b", "--factory-startup", "--disable-autoexec",
                              "--python-exit-code", "1", "--python", str(script), "--",
                              str(IMPORTERS / "greenware-blender"), str(panel), phase], cwd=tmp_path,
                             capture_output=True, text=True, timeout=180)
        assert run.returncode == 0, (phase, run.stdout[-4000:], run.stderr[-4000:])
