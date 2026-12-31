"""Bring a Greenware bundle into Unreal 5.9: every level into one static mesh, set up by Greenware itself.

Standard library and `unreal` only. The GLBs are read by greenware_glb, not by Unreal's glTF importer,
which keeps only the first level, switches Nanite on and makes a material per import.
- Frame: glTF (x, y, z) metres becomes Unreal (100x, 100z, 100y) centimetres. Swapping two axes mirrors
  space, which turns glTF's counter-clockwise front faces into the clockwise ones Unreal expects, so the
  triangles keep glTF's index order. (Measured in M0-04: reversing them showed the box's insides.)
- Every option is set here: Nanite off, reduction off on every level, normals kept, full-precision UVs,
  no lightmap UVs (they would overwrite the value sets).
- Materials are bound by role: /Game/Greenware/Roles/MI_<role>, or MI_<role>_TwoSided for a role that holds
  a sheet (glTF doubleSided), made once and reused by every import. A one-sided role whose own name ends in
  _TwoSided or _OneSided is MI_<role>_OneSided (greenware_roles), so each role and sidedness has its own name.
  Unreal's names ignore case, so a role that differs from another only in case is refused. A project binds its
  own by making that instance itself. Greenware tags the instances it makes (GreenwareMade, with the role and
  sidedness, GreenwareRole and GreenwareTwoSided); on reimport, a slot holding one of
  those follows the bundle, so when a role becomes a sheet its slot moves to MI_<role>_TwoSided; so does an empty
  slot, whose material was deleted. Any other
  material in a slot is the project's and stays: its own instances, and untagged ones from before the tag.
- Moving parts: an asset with slides or hinges becomes a Blueprint, BP_<asset>, with one static mesh
  component per node: the asset's root mesh, then each moving part's mesh attached to its parent's, its
  pivot at the joint. Each moving part's component carries its joint in tags: greenware_joint:<kind>,
  greenware_axis:<x,y,z> (the component's own frame; a hinge's axis is turned round, since the frame change
  mirrors space and so turns a rotation's sense), and greenware_limits:<low,high> in the bundle's units
  (metres for a slide, degrees for a hinge). Each node's mesh is its own static mesh, named after the node.
  An asset without moving parts stays one static mesh. On a reimport the components follow the bundle:
  found by name, moved under their node's parent, and removed when Greenware made them for a moving part the
  bundle no longer has. A component without Greenware's joint tags is the project's and stays; one under a
  component that would go is refused before anything changes.
- Collision and gameplay data: see gameplay.py. Greenware's shapes, named greenware_<group>, become the static
  mesh's simple collision; the project's own shapes and mass stay through a reimport.
- Attachment points: each is a static mesh socket, socket_<name>, on the static mesh of the node its part
  rides in (the asset's own mesh, or a moving part's), tagged "greenware". On a reimport, Greenware's
  sockets follow the bundle: moved, added, or removed when gone. A socket without the tag is the project's
  and stays; a bundle socket with the same name as one of the project's is refused before anything changes.
- A skinned asset (M0-20): Unreal's own glTF import (Interchange) makes the SkeletalMesh, its Skeleton and
  PhysicsAsset and the test clip's AnimSequence from level 0's GLB, under <destination>/<asset>/SkeletalMeshes,
  in the same frame (glTF (x, y, z) metres is (100x, 100z, 100y) centimetres). Greenware cannot build a skeleton
  or a clip from Python itself. For characters with sockets or collision, enable Unreal 5.9's bundled Editor
  Toolset and Physics Toolsets plugins. The hand markers become mesh sockets and authored shapes live on the
  matching bodies in a Greenware-owned PhysicsAsset. It binds each material slot to its role's instance,
  and removes the materials Interchange made. A reimport is Interchange's (a proposal, for M0's end).
"""
from __future__ import annotations

import hashlib
import json
import math
import struct
import tempfile
import zlib
from pathlib import Path
from uuid import uuid4

import unreal

from . import actions, character, gameplay
from .bundle import AssetInput, read_asset
from .greenware_name_contract import UNREAL_TAG, name_contract
from .greenware_roles import gltf_role, look_key, role_material_name, texture_bytes
from .greenware_switch import screen_sizes, switch_distances

IMPORTER = "greenware-unreal 0.0.0"
ROOT = "/Game/Greenware"
BASE_MATERIAL = f"{ROOT}/M_GreenwareLook"
TEXTURED_MATERIAL = f"{ROOT}/M_GreenwareTextured"
TEX_ROOT = f"{ROOT}/Textures"
MADE_TAG = "GreenwareMade"  # asset metadata on the role instances Greenware makes itself
LOOK_TAG = "GreenwareLook"
ROLE_TAG, SIDED_TAG = "GreenwareRole", "GreenwareTwoSided"  # and the role and sidedness it made them for


def to_unreal(v):
    return unreal.Vector(100.0 * v[0], 100.0 * v[2], 100.0 * v[1])


def to_unreal_normal(v):
    return unreal.Vector(v[0], v[2], v[1])


SOCKET_TAG = "greenware"


def to_unreal_rotation(q):
    """A glTF rotation (x, y, z, w) as an Unreal rotator. Swapping Y and Z mirrors space, which turns a
    rotation about a about (-x, -z, -y)."""
    x, y, z, w = q
    return unreal.Quat(-x, -z, -y, w).rotator()


def joint_tags(joint: dict) -> list:
    """A joint in Unreal's frame: program (x, y, z) is glTF (x, z, -y), which is Unreal (x, -y, z). The
    mirror turns a rotation's sense, so a hinge's axis is negated: a positive angle turns as the bundle says."""
    x, y, z = joint["axis"]
    axis = (x, -y, z) if joint["kind"] == "slide" else (-x, y, -z)
    lo, hi = joint["limits"]
    return [f"greenware_joint:{joint['kind']}", "greenware_axis:" + ",".join(repr(float(c) + 0.0) for c in axis),
            f"greenware_limits:{float(lo)!r},{float(hi)!r}"]


def _bind_vertex_color(mat, colour):
    mel = unreal.MaterialEditingLibrary
    vertex = mel.create_material_expression(mat, unreal.MaterialExpressionVertexColor, -400, -140)
    product = mel.create_material_expression(mat, unreal.MaterialExpressionMultiply, -150, 0)
    mel.connect_material_expressions(colour, "", product, "A")
    mel.connect_material_expressions(vertex, "", product, "B")
    mel.connect_material_property(product, "", unreal.MaterialProperty.MP_BASE_COLOR)


MESH_USES = ("used_with_skeletal_mesh", "used_with_instanced_static_meshes")


def _base_material():
    """Greenware's one base material, made once. It is marked for skeletal meshes too (M0-20), as Unreal asks of
    any material a skinned mesh draws with; the interactive editor marks it itself, an unattended one may not
    (not measured apart from the slot binding, which was the checker's cause)."""
    if unreal.EditorAssetLibrary.does_asset_exist(BASE_MATERIAL):
        mat = unreal.EditorAssetLibrary.load_asset(BASE_MATERIAL)
        colour = unreal.MaterialEditingLibrary.get_material_property_input_node(mat, unreal.MaterialProperty.MP_BASE_COLOR)
        # A base material from before M1-01 draws its BaseColor parameter straight into base colour. Unreal's
        # Python reads an expression's parameter name only through get_editor_property.
        legacy = (isinstance(colour, unreal.MaterialExpressionVectorParameter)
                  and str(colour.get_editor_property("parameter_name")) == "BaseColor")
        if legacy:
            for prop, name in ((unreal.MaterialProperty.MP_ROUGHNESS, "Roughness"),
                               (unreal.MaterialProperty.MP_METALLIC, "Metallic")):
                node = unreal.MaterialEditingLibrary.get_material_property_input_node(mat, prop)
                legacy = (legacy and isinstance(node, unreal.MaterialExpressionScalarParameter)
                          and str(node.get_editor_property("parameter_name")) == name)
        if legacy:
            _bind_vertex_color(mat, colour)
        if legacy or not all(mat.get_editor_property(k) for k in MESH_USES):
            for flag in MESH_USES:
                mat.set_editor_property(flag, True)
            unreal.MaterialEditingLibrary.recompile_material(mat)
            unreal.EditorAssetLibrary.save_loaded_asset(mat)
        return mat
    tools = unreal.AssetToolsHelpers.get_asset_tools()
    mat = tools.create_asset("M_GreenwareLook", ROOT, unreal.Material, unreal.MaterialFactoryNew())
    mel = unreal.MaterialEditingLibrary
    colour = mel.create_material_expression(mat, unreal.MaterialExpressionVectorParameter, -400, 0)
    colour.set_editor_property("parameter_name", "BaseColor")
    metal = mel.create_material_expression(mat, unreal.MaterialExpressionScalarParameter, -400, 200)
    metal.set_editor_property("parameter_name", "Metallic")
    rough = mel.create_material_expression(mat, unreal.MaterialExpressionScalarParameter, -400, 300)
    rough.set_editor_property("parameter_name", "Roughness")
    rough.set_editor_property("default_value", 0.5)
    _bind_vertex_color(mat, colour)
    mel.connect_material_property(metal, "", unreal.MaterialProperty.MP_METALLIC)
    mel.connect_material_property(rough, "", unreal.MaterialProperty.MP_ROUGHNESS)
    for flag in MESH_USES:
        mat.set_editor_property(flag, True)
    mel.recompile_material(mat)
    unreal.EditorAssetLibrary.save_loaded_asset(mat)
    return mat


def _constant_png(rgba=b"\xff\xff\xff\xff") -> bytes:
    """One linear or colour sample for an unassigned texture slot."""
    def chunk(tag: bytes, data: bytes) -> bytes:
        return struct.pack(">I", len(data)) + tag + data + struct.pack(">I", zlib.crc32(tag + data) & 0xFFFFFFFF)

    ihdr = struct.pack(">IIBBBBB", 1, 1, 8, 6, 0, 0, 0)
    idat = zlib.compress(b"\x00" + rgba)
    return b"\x89PNG\r\n\x1a\n" + chunk(b"IHDR", ihdr) + chunk(b"IDAT", idat) + chunk(b"IEND", b"")


def _import_texture(name: str, png_bytes: bytes, *, srgb: bool, normal=False, flip=False):
    """Import or reuse a Texture2D under /Game/Greenware/Textures/ from raw PNG bytes. With `flip`, Unreal turns
    a normal map's green over as it builds the texture."""
    asset_path = f"{TEX_ROOT}/{name}"
    existing = unreal.EditorAssetLibrary.does_asset_exist(asset_path)
    if existing:
        tex = unreal.EditorAssetLibrary.load_asset(asset_path)
    else:
        with tempfile.TemporaryDirectory(prefix="gw-ue-tex-") as tmp:
            png_path = Path(tmp) / f"{name}.png"
            png_path.write_bytes(png_bytes)
            task = unreal.AssetImportTask()
            task.set_editor_property("filename", str(png_path))
            task.set_editor_property("destination_path", TEX_ROOT)
            task.set_editor_property("destination_name", name)
            task.set_editor_property("automated", True)
            task.set_editor_property("replace_existing", True)
            task.set_editor_property("save", True)
            unreal.AssetToolsHelpers.get_asset_tools().import_asset_tasks([task])
        tex = unreal.EditorAssetLibrary.load_asset(asset_path)
    if tex is None:
        raise RuntimeError(f"Unreal could not import embedded texture {asset_path}")
    compression = unreal.TextureCompressionSettings
    mode = compression.TC_NORMALMAP if normal else compression.TC_MASKS
    if not srgb and (tex.get_editor_property("srgb") or tex.get_editor_property("compression_settings") != mode
                     or (normal and tex.get_editor_property("flip_green_channel") != flip)):
        if existing:
            kind = "tangent normal" if normal else "mask"
            raise ValueError(f"{asset_path} no longer uses Greenware's linear {kind} settings. "
                             "Keep the edited asset under a different name.")
        tex.set_editor_property("compression_settings", mode)
        tex.set_editor_property("srgb", False)
        if normal:
            tex.set_editor_property("flip_green_channel", flip)
        unreal.EditorAssetLibrary.save_loaded_asset(tex)
    return tex


def _embedded_texture(glb, tex_info: dict | None, *, srgb: bool, normal=False):
    """Extract an embedded glTF texture from the GLB binary chunk, deduplicated by SHA-256."""
    if glb is None or not tex_info:
        return None
    raw = texture_bytes(glb, tex_info)
    digest = hashlib.sha256(raw).hexdigest()[:16]
    # glTF's green points up the picture. Unreal rebuilds the tangents and reads green as down it. The name differs
    # from the "_normal" of Greenware 0.1.7 and earlier, which kept green as it was, so placed assets keep theirs.
    suffix = "normal_up" if normal else "srgb" if srgb else "lin"
    return _import_texture(f"T_Greenware_{digest}_{suffix}", raw, srgb=srgb, normal=normal, flip=normal)


def _textured_material(emissive=False, *, normal=False, occlusion=False):
    """Parent material for Greenware roles carrying embedded textures or MASK/BLEND alpha.
    Kept separate from M_GreenwareLook so older untextured projects keep their exact base graph."""
    path = f"{ROOT}/M_GreenwareEmissive" if emissive else TEXTURED_MATERIAL
    # Never add samples to an existing parent. Keep old placements and
    # roles without detail on their original material and shader graph.
    path += ("Normal" if normal else "") + ("Occlusion" if occlusion else "")
    if unreal.EditorAssetLibrary.does_asset_exist(path):
        mat = unreal.EditorAssetLibrary.load_asset(path)
        if not all(mat.get_editor_property(k) for k in MESH_USES):
            for flag in MESH_USES:
                mat.set_editor_property(flag, True)
            unreal.MaterialEditingLibrary.recompile_material(mat)
            unreal.EditorAssetLibrary.save_loaded_asset(mat)
        return mat
    white_srgb = _import_texture("T_GreenwareWhite", _constant_png(), srgb=True)
    white_lin = _import_texture("T_GreenwareWhiteLinear", _constant_png(), srgb=False)
    if normal:
        flat = _constant_png(b"\x80\x80\xff\xff")
        default_normal = _import_texture("T_GreenwareFlatNormal", flat, srgb=False, normal=True)
    tools = unreal.AssetToolsHelpers.get_asset_tools()
    mat = tools.create_asset(path.rsplit("/", 1)[-1], ROOT, unreal.Material, unreal.MaterialFactoryNew())
    mel = unreal.MaterialEditingLibrary

    def _connect(src, src_pin: str, dst, dst_pin: str) -> None:
        if not mel.connect_material_expressions(src, src_pin, dst, dst_pin):
            raise RuntimeError(f"Unreal could not connect {src.get_name()}.{src_pin} -> {dst.get_name()}.{dst_pin}")

    def _connect_prop(src, src_pin: str, prop) -> None:
        if not mel.connect_material_property(src, src_pin, prop):
            raise RuntimeError(f"Unreal could not connect {src.get_name()}.{src_pin} -> {prop}")

    colour = mel.create_material_expression(mat, unreal.MaterialExpressionVectorParameter, -600, -100)
    colour.set_editor_property("parameter_name", "BaseColor")
    colour.set_editor_property("default_value", unreal.LinearColor(1.0, 1.0, 1.0, 1.0))

    base_map = mel.create_material_expression(mat, unreal.MaterialExpressionTextureSampleParameter2D, -600, 100)
    base_map.set_editor_property("parameter_name", "BaseMap")
    base_map.set_editor_property("texture", white_srgb)
    base_map.set_editor_property("sampler_type", unreal.MaterialSamplerType.SAMPLERTYPE_COLOR)

    vertex = mel.create_material_expression(mat, unreal.MaterialExpressionVertexColor, -400, -280)

    mul_ct = mel.create_material_expression(mat, unreal.MaterialExpressionMultiply, -320, 0)
    _connect(colour, "", mul_ct, "A")
    _connect(base_map, "", mul_ct, "B")

    mul_cv = mel.create_material_expression(mat, unreal.MaterialExpressionMultiply, -140, -60)
    _connect(mul_ct, "", mul_cv, "A")
    _connect(vertex, "", mul_cv, "B")
    _connect_prop(mul_cv, "", unreal.MaterialProperty.MP_BASE_COLOR)

    # Metallic (glTF B channel) and Roughness (glTF G channel) multiplied by scalar factors.
    mr_map = mel.create_material_expression(mat, unreal.MaterialExpressionTextureSampleParameter2D, -600, 380)
    mr_map.set_editor_property("parameter_name", "MRMap")
    mr_map.set_editor_property("texture", white_lin)
    mr_map.set_editor_property("sampler_type", unreal.MaterialSamplerType.SAMPLERTYPE_MASKS)

    metal = mel.create_material_expression(mat, unreal.MaterialExpressionScalarParameter, -600, 620)
    metal.set_editor_property("parameter_name", "Metallic")
    mul_m = mel.create_material_expression(mat, unreal.MaterialExpressionMultiply, -240, 360)
    _connect(metal, "", mul_m, "A")
    _connect(mr_map, "B", mul_m, "B")
    _connect_prop(mul_m, "", unreal.MaterialProperty.MP_METALLIC)

    rough = mel.create_material_expression(mat, unreal.MaterialExpressionScalarParameter, -600, 720)
    rough.set_editor_property("parameter_name", "Roughness")
    rough.set_editor_property("default_value", 0.5)
    mul_r = mel.create_material_expression(mat, unreal.MaterialExpressionMultiply, -240, 500)
    _connect(rough, "", mul_r, "A")
    _connect(mr_map, "G", mul_r, "B")
    _connect_prop(mul_r, "", unreal.MaterialProperty.MP_ROUGHNESS)

    # Alpha = BaseColor.A * BaseMap.A -> wired to OpacityMask (BLEND_MASKED) and Opacity (BLEND_TRANSLUCENT).
    mul_a = mel.create_material_expression(mat, unreal.MaterialExpressionMultiply, -240, 180)
    _connect(colour, "A", mul_a, "A")
    _connect(base_map, "A", mul_a, "B")
    _connect_prop(mul_a, "", unreal.MaterialProperty.MP_OPACITY_MASK)
    _connect_prop(mul_a, "", unreal.MaterialProperty.MP_OPACITY)
    if emissive:
        glow = mel.create_material_expression(mat, unreal.MaterialExpressionVectorParameter, -600, 680)
        glow.set_editor_property("parameter_name", "Glow")
        energy = mel.create_material_expression(mat, unreal.MaterialExpressionScalarParameter, -600, 820)
        energy.set_editor_property("parameter_name", "GlowStrength")
        emissive_rgb = mel.create_material_expression(mat, unreal.MaterialExpressionMultiply, -240, 700)
        _connect(glow, "", emissive_rgb, "A")
        _connect(energy, "", emissive_rgb, "B")
        _connect_prop(emissive_rgb, "", unreal.MaterialProperty.MP_EMISSIVE_COLOR)

    def detail_pair(image, amount, default, sampler, y):
        texture = mel.create_material_expression(mat, unreal.MaterialExpressionTextureSampleParameter2D, -830, y)
        texture.set_editor_property("parameter_name", image)
        texture.set_editor_property("texture", default)
        texture.set_editor_property("sampler_type", sampler)
        strength = mel.create_material_expression(mat, unreal.MaterialExpressionScalarParameter, -830, y + 290)
        strength.set_editor_property("parameter_name", amount)
        strength.set_editor_property("default_value", 1.0)
        return texture, strength

    if normal:
        sample, scale = detail_pair("NormalMap", "NormalScale", default_normal,
                                    unreal.MaterialSamplerType.SAMPLERTYPE_NORMAL, 1060)
        # Unreal unpacks the tangent sample. Apply the glTF scalar to
        # the two lateral components, then restore a unit vector.
        pair = mel.create_material_expression(mat, unreal.MaterialExpressionAppendVector, -560, 1350)
        _connect(scale, "", pair, "A")
        _connect(scale, "", pair, "B")
        one = mel.create_material_expression(mat, unreal.MaterialExpressionConstant, -560, 1490)
        one.set_editor_property("r", 1.0)
        xyz = mel.create_material_expression(mat, unreal.MaterialExpressionAppendVector, -380, 1340)
        _connect(pair, "", xyz, "A")
        _connect(one, "", xyz, "B")
        scaled = mel.create_material_expression(mat, unreal.MaterialExpressionMultiply, -210, 1090)
        _connect(sample, "", scaled, "A")
        _connect(xyz, "", scaled, "B")
        unit = mel.create_material_expression(mat, unreal.MaterialExpressionNormalize, -60, 1080)
        _connect(scaled, "", unit, "")
        _connect_prop(unit, "", unreal.MaterialProperty.MP_NORMAL)

    if occlusion:
        sample, strength = detail_pair("OcclusionMap", "OcclusionStrength", white_lin,
                                       unreal.MaterialSamplerType.SAMPLERTYPE_MASKS, 1710)
        ambient = mel.create_material_expression(mat, unreal.MaterialExpressionLinearInterpolate, -230, 1730)
        ambient.set_editor_property("const_a", 1.0)
        _connect(sample, "R", ambient, "B")
        _connect(strength, "", ambient, "Alpha")
        _connect_prop(ambient, "", unreal.MaterialProperty.MP_AMBIENT_OCCLUSION)

    for flag in MESH_USES:
        mat.set_editor_property(flag, True)
    mel.recompile_material(mat)
    unreal.EditorAssetLibrary.save_loaded_asset(mat)
    return mat


def made_by_greenware(material) -> bool:
    """Whether Greenware made this role instance (it tags those when it makes them). A found instance is
    never tagged, so a project's own, or one older than the tag, reads as the project's."""
    return material is not None and unreal.EditorAssetLibrary.get_metadata_tag(material, MADE_TAG) == "1"


def _role_conflict(role: str, two_sided: bool) -> str | None:
    """Why this request cannot use the role instance under its name. Each role and sidedness has its own name
    (greenware_roles), but Unreal's names ignore case, so a role that differs only in case finds another role's
    instance; and Greenware may have made the instance there for another request."""
    name = "MI_" + role_material_name(role, two_sided)
    path = f"{ROOT}/Roles/{name}"
    if not unreal.EditorAssetLibrary.does_asset_exist(path):
        return None
    mi = unreal.EditorAssetLibrary.load_asset(path)
    tagged = unreal.EditorAssetLibrary.get_metadata_tag(mi, ROLE_TAG) if made_by_greenware(mi) else ""
    owner = f" (made for role {tagged!r})" if tagged else ""
    if mi.get_name() != name:
        return (f"role {role!r} would be bound to {mi.get_name()}{owner}: Unreal's names ignore case, so roles that "
                "differ only in case cannot share a project; rename one of them")
    made = (tagged, unreal.EditorAssetLibrary.get_metadata_tag(mi, SIDED_TAG) == "1")
    if tagged and made != (role, two_sided):
        return f"{name} was made for role {tagged!r}, not for role {role!r}: rename or remove it to import"
    return None


def check_roles(glbs) -> None:
    """Before any asset changes: no two of the bundle's roles differ only in case (Unreal's slot and instance names
    could not tell them apart), and every role instance it asks for is free for it."""
    roles: dict[str, str] = {}
    for glb in glbs:
        for gl in glb.json.get("materials", []):
            role = gltf_role(gl, gl["name"])
            other = roles.setdefault(role.casefold(), role)
            if other != role:
                raise ValueError(f"roles {other!r} and {role!r} differ only in case: Unreal's names ignore case, so "
                                 "one asset cannot hold both; rename one of them")
            problem = _role_conflict(role, bool(gl.get("doubleSided", False)))
            if problem:
                raise ValueError(problem)


def _apply_role_look(mi, gl_material: dict, two_sided: bool, glb=None) -> None:
    """Configure a Greenware-owned MaterialInstanceConstant from its glTF PBR material definition."""
    mel = unreal.MaterialEditingLibrary
    pbr = gl_material.get("pbrMetallicRoughness", {})
    alpha_mode = gl_material.get("alphaMode", "OPAQUE")
    base_tex_info = pbr.get("baseColorTexture")
    mr_tex_info = pbr.get("metallicRoughnessTexture")
    normal = gl_material.get("normalTexture")
    occlusion = gl_material.get("occlusionTexture")
    if any(t and t.get("texCoord", 0) != 0 for t in (normal, occlusion)):
        raise ValueError("Greenware surface maps require UV0")
    glow = gl_material.get("emissiveFactor")
    needs_textured = bool(glow or base_tex_info or mr_tex_info or normal or occlusion or alpha_mode in ("MASK", "BLEND"))

    parent = (_textured_material(glow is not None, normal=bool(normal), occlusion=bool(occlusion))
              if needs_textured else _base_material())
    mel.set_material_instance_parent(mi, parent)

    overrides = mi.get_editor_property("base_property_overrides")
    overrides.set_editor_property("override_two_sided", two_sided)
    overrides.set_editor_property("two_sided", two_sided)
    if alpha_mode == "MASK":
        overrides.set_editor_property("override_blend_mode", True)
        overrides.set_editor_property("blend_mode", unreal.BlendMode.BLEND_MASKED)
        overrides.set_editor_property("override_opacity_mask_clip_value", True)
        overrides.set_editor_property("opacity_mask_clip_value", float(gl_material.get("alphaCutoff", 0.5)))
    elif alpha_mode == "BLEND":
        overrides.set_editor_property("override_blend_mode", True)
        overrides.set_editor_property("blend_mode", unreal.BlendMode.BLEND_TRANSLUCENT)
        overrides.set_editor_property("override_opacity_mask_clip_value", False)
    else:
        overrides.set_editor_property("override_blend_mode", False)
        overrides.set_editor_property("override_opacity_mask_clip_value", False)
    mi.set_editor_property("base_property_overrides", overrides)

    r, g, b, a = pbr.get("baseColorFactor", [0.6, 0.6, 0.6, 1.0])
    mel.set_material_instance_vector_parameter_value(mi, "BaseColor", unreal.LinearColor(r, g, b, a))
    mel.set_material_instance_scalar_parameter_value(mi, "Metallic", float(pbr.get("metallicFactor", 0.0)))
    mel.set_material_instance_scalar_parameter_value(mi, "Roughness", float(pbr.get("roughnessFactor", 0.5)))
    if glow is not None:
        ext = gl_material.get("extensions", {}).get("KHR_materials_emissive_strength", {})
        mel.set_material_instance_vector_parameter_value(mi, "Glow", unreal.LinearColor(*glow, 1.0))
        mel.set_material_instance_scalar_parameter_value(mi, "GlowStrength", float(ext.get("emissiveStrength", 1.)))
    if needs_textured:
        base_tex = (_embedded_texture(glb, base_tex_info, srgb=True)
                    or _import_texture("T_GreenwareWhite", _constant_png(), srgb=True))
        mr_tex = (_embedded_texture(glb, mr_tex_info, srgb=False)
                  or _import_texture("T_GreenwareWhiteLinear", _constant_png(), srgb=False))
        mel.set_material_instance_texture_parameter_value(mi, "BaseMap", base_tex)
        mel.set_material_instance_texture_parameter_value(mi, "MRMap", mr_tex)
    for info, name, amount, key in ((normal, "NormalMap", "NormalScale", "scale"),
                                    (occlusion, "OcclusionMap", "OcclusionStrength", "strength")):
        if info is None:
            continue
        texture = _embedded_texture(glb, info, srgb=False, normal=name == "NormalMap")
        if (not texture or not mel.set_material_instance_texture_parameter_value(mi, name, texture)
                or not mel.set_material_instance_scalar_parameter_value(mi, amount, float(info.get(key, 1.0)))):
            raise RuntimeError(f"Could not bind {name} and {amount} on {mi.get_name()}")
    mel.update_material_instance(mi)


def _legacy_look(mi, gl) -> bool:
    """An instance from before the authored digest. Reuse only a matching plain opaque material."""
    pbr = gl.get("pbrMetallicRoughness", {})
    if ("emissiveFactor" in gl or "normalTexture" in gl or "occlusionTexture" in gl
            or "baseColorTexture" in pbr or "metallicRoughnessTexture" in pbr
            or gl.get("alphaMode", "OPAQUE") != "OPAQUE" or not mi.get_base_material()
            or mi.get_base_material().get_name() != "M_GreenwareLook"):
        return False
    mel = unreal.MaterialEditingLibrary
    c = mel.get_material_instance_vector_parameter_value(mi, "BaseColor")
    expected = [*pbr.get("baseColorFactor", [0.6, 0.6, 0.6, 1.0]),
                pbr.get("metallicFactor", 0.), pbr.get("roughnessFactor", 0.5)]
    actual = [c.r, c.g, c.b, c.a, mel.get_material_instance_scalar_parameter_value(mi, "Metallic"),
              mel.get_material_instance_scalar_parameter_value(mi, "Roughness")]
    return all(abs(x - y) <= 1.e-6 for x, y in zip(expected, actual))


def role_material(slot: str, gl_material: dict, glb=None):
    role = gltf_role(gl_material, slot)
    two_sided = bool(gl_material.get("doubleSided", False))
    name = "MI_" + role_material_name(role, two_sided)
    path = f"{ROOT}/Roles/{name}"
    problem = _role_conflict(role, two_sided)
    if problem:
        raise ValueError(problem)
    look = look_key(glb, gl_material)
    if "normalTexture" in gl_material:
        # An instance made by Greenware 0.1.7 or earlier samples a map with its green the other way.
        look = hashlib.sha256(f"green up {look}".encode()).hexdigest()
    folder = f"{ROOT}/Roles"
    library = unreal.EditorAssetLibrary
    if library.does_asset_exist(path):
        mi = library.load_asset(path)
        if not made_by_greenware(mi):
            return mi
        previous = library.get_metadata_tag(mi, LOOK_TAG)
        if previous == look or (not previous and _legacy_look(mi, gl_material)):
            return mi
        # Other assets and the previous revision can still use this instance. Never
        # write to a live material while staging a mesh, even on a successful update.
        folder = f"{folder}/Variants/{look[:24]}"
        path = f"{folder}/{name}"
        if library.does_asset_exist(path):
            mi = library.load_asset(path)
            if (made_by_greenware(mi) and library.get_metadata_tag(mi, LOOK_TAG) == look
                    and library.get_metadata_tag(mi, ROLE_TAG) == role and mi.get_name() == name):
                return mi
            raise ValueError(f"{path} already belongs to another material. Move it or choose another role.")
    tools = unreal.AssetToolsHelpers.get_asset_tools()
    mi = tools.create_asset(name, folder, unreal.MaterialInstanceConstant,
                            unreal.MaterialInstanceConstantFactoryNew())
    if mi is None or mi.get_name() != name:
        raise RuntimeError(f"Unreal could not make the role instance {path}")
    try:
        _apply_role_look(mi, gl_material, two_sided, glb=glb)
        library.set_metadata_tag(mi, MADE_TAG, "1")
        library.set_metadata_tag(mi, ROLE_TAG, role)
        library.set_metadata_tag(mi, SIDED_TAG, "1" if two_sided else "0")
        library.set_metadata_tag(mi, LOOK_TAG, look)
        if not library.save_loaded_asset(mi):
            raise RuntimeError(f"could not save the role material {path}")
    except Exception as exc:
        # Only this newly created object is ours. An incomplete, untagged instance
        # would look like a project override on the next import.
        if not library.delete_loaded_asset(mi):
            raise RuntimeError(f"Unreal could not discard the unfinished role material {path}. "
                               "Inspect it before retrying the import.") from exc
        raise
    return mi


def _level_mesh(glb, slots: list[str], mesh_index: int = 0):
    """One level's mesh (the root's, or a moving part's node's) as a DynamicMesh, with material IDs that index
    `slots` (extended as needed)."""
    mesh = unreal.DynamicMesh()
    prims = glb.primitives(mesh_index)
    n_uv = max(len([k for k in p if k.startswith("TEXCOORD_")]) for p in prims)
    has_color = any("COLOR_0" in p for p in prims)
    unreal.GeometryScript_UVs.set_num_uv_sets(mesh, max(1, n_uv))
    unreal.GeometryScript_Materials.enable_material_i_ds(mesh)
    for prim in prims:
        if prim["material"] not in slots:
            slots.append(prim["material"])
        buffers = unreal.GeometryScriptSimpleMeshBuffers()
        buffers.vertices = [to_unreal(p) for p in prim["POSITION"]]
        buffers.normals = [to_unreal_normal(n) for n in prim["NORMAL"]]
        if has_color:
            colors = prim.get("COLOR_0")
            buffers.vertex_colors = ([unreal.LinearColor(*c[:3], c[3] if len(c) == 4 else 1.0) for c in colors]
                                     if colors is not None else [unreal.LinearColor(1, 1, 1, 1)] * len(prim["POSITION"]))
        for i in range(n_uv):
            key = f"TEXCOORD_{i}"
            if key in prim:
                buffers.set_editor_property(f"uv{i}", [unreal.Vector2D(u, v) for u, v in prim[key]])
        idx = prim["indices"]
        buffers.triangles = [unreal.IntVector(idx[i], idx[i + 1], idx[i + 2]) for i in range(0, len(idx), 3)]
        unreal.GeometryScript_MeshEdits.append_buffers_to_mesh(mesh, buffers, slots.index(prim["material"]))
    return mesh


def _create_mesh(meshes, asset_path):
    options = unreal.GeometryScriptCreateNewStaticMeshAssetOptions()
    options.enable_nanite = False
    options.enable_collision = False
    options.enable_recompute_normals = False
    options.enable_recompute_tangents = True
    options.use_original_vertex_order = True
    sm, outcome = unreal.GeometryScript_NewAssetUtils.create_new_static_mesh_asset_from_mesh_lods(
        meshes, asset_path, options)
    if outcome != unreal.GeometryScriptOutcomePins.SUCCESS:
        raise RuntimeError(f"Unreal could not make the static mesh {asset_path}")
    return sm


def _configure(sm, materials):
    subsystem = unreal.get_editor_subsystem(unreal.StaticMeshEditorSubsystem)
    nanite = subsystem.get_nanite_settings(sm)
    nanite.enabled = False
    subsystem.set_nanite_settings(sm, nanite, apply_changes=False)
    for lod in range(sm.get_num_lods()):
        build = subsystem.get_lod_build_settings(sm, lod)
        build.use_full_precision_u_vs = True
        build.generate_lightmap_u_vs = False
        build.recompute_normals = False
        build.remove_degenerates = False
        subsystem.set_lod_build_settings(sm, lod, build)
        reduction = subsystem.get_lod_reduction_settings(sm, lod)
        reduction.percent_triangles = 1.0
        reduction.percent_vertices = 1.0
        subsystem.set_lod_reduction_settings(sm, lod, reduction)
    sm.set_editor_property("static_materials", materials)


def _stage_mesh(meshes, materials):
    """Build the replacement in the transient package, outside the project's asset registry."""
    staged = unreal.StaticMesh()
    staged.set_editor_property("static_materials", materials)
    options = unreal.GeometryScriptCopyMeshToAssetOptions()
    options.use_original_vertex_order = True
    options.enable_recompute_tangents = True
    options.emit_transaction = False
    for i, mesh in enumerate(meshes):
        lod = unreal.GeometryScriptMeshWriteLOD()
        lod.lod_index = i
        _, outcome = unreal.GeometryScript_AssetUtils.copy_mesh_to_static_mesh(mesh, staged, options, lod, False)
        if outcome != unreal.GeometryScriptOutcomePins.SUCCESS:
            raise RuntimeError(f"could not stage far level {i}")
    _configure(staged, materials)
    return staged


def _replace_levels(target, source):
    """Copy native source models into the existing UObject; actors continue to reference it."""
    editor = unreal.get_editor_subsystem(unreal.StaticMeshEditorSubsystem)
    if target.get_num_lods() > source.get_num_lods() and not editor.remove_lods(target):
        raise RuntimeError("could not remove obsolete far levels")
    target.set_editor_property("static_materials", source.static_materials)
    for i in range(source.get_num_lods()):
        if editor.set_lod_from_static_mesh(target, i, source, i, True) != i:
            raise RuntimeError(f"could not copy far level {i}")
    editor.set_nanite_settings(target, editor.get_nanite_settings(source), apply_changes=True)


def _save_mesh(mesh):
    if not unreal.EditorAssetLibrary.save_loaded_asset(mesh, only_if_is_dirty=False):
        raise RuntimeError("could not save the static mesh")


def _socket_state(sm) -> list:
    """Greenware's sockets on a mesh, as (name, location, rotation): fresh copies, since Unreal may hand back
    views of the mesh's own values."""
    out = []
    for s in sm.get_sockets_by_tag(SOCKET_TAG):
        v, r = s.relative_location, s.relative_rotation
        out.append((str(s.socket_name), unreal.Vector(v.x, v.y, v.z), unreal.Rotator(roll=r.roll, pitch=r.pitch, yaw=r.yaw)))
    return out


def _check_sockets(sm, sockets: list) -> None:
    """Before any change: none of the bundle's sockets takes the name of one of the project's own."""
    if sm is None:
        return
    for name, _, _ in sockets:
        s = sm.find_socket(name)
        if s is not None and s.tag != SOCKET_TAG:
            raise ValueError(f"{sm.get_name()} already has a socket {name} of the project's own")


def _set_sockets(sm, sockets: list) -> None:
    """Greenware's sockets on a mesh become `sockets`, [(name, location, rotation)]: moved, added, or removed
    when gone. A socket without Greenware's tag is the project's and stays."""
    keep = {name for name, _, _ in sockets}
    for s in list(sm.get_sockets_by_tag(SOCKET_TAG)):
        if str(s.socket_name) not in keep:
            sm.remove_socket(s)
    for name, location, rotation in sockets:
        s = sm.find_socket(name)
        if s is None:
            s = unreal.new_object(unreal.StaticMeshSocket, outer=sm)
            s.set_editor_property("socket_name", unreal.Name(name))
            s.set_editor_property("tag", SOCKET_TAG)
            sm.add_socket(s)
        s.set_editor_property("relative_location", location)
        s.set_editor_property("relative_rotation", rotation)
        s.set_editor_property("relative_scale", unreal.Vector(1.0, 1.0, 1.0))
    sm.modify()


def _sockets_by_node(nodes: list, attachments: list) -> dict:
    """Each attachment point's socket, (name, location, rotation) in its node's frame, by its node's index."""
    names = {a["node"] for a in attachments}
    out: dict = {}
    for n in nodes:
        if n["name"] not in names:
            continue
        if n["mesh"] is not None or n["parent"] is None:
            raise ValueError(f"attachment point {n['name']} is not an empty node under another")
        out.setdefault(n["parent"], []).append((n["name"], to_unreal(n["translation"]), to_unreal_rotation(n["rotation"])))
    missing = names - {s[0] for v in out.values() for s in v}
    if missing:
        raise ValueError(f"the level has no nodes {sorted(missing)}")
    return out


def import_bundle(bundle_dir: str, destination: str = f"{ROOT}/Assets", loaded: list | None = None):
    """Import or reimport the bundle: a static mesh, or a Blueprint when the asset has moving parts. Existing
    actors and their overrides keep the same mesh objects. Given a list, `loaded` receives each GLB read, as file,
    sha256 and bytes, of the very bytes the meshes are made from (the matrix's receipt reports them)."""
    return _import_read(read_asset(Path(bundle_dir), loaded), destination)


def _import_read(bundle: AssetInput, destination):
    """Import the same checked bytes that the scene or asset reader recorded."""
    sidecar, glbs = bundle.sidecar, bundle.levels
    name = sidecar["asset"]
    check_roles(glbs)
    painted = any("COLOR_0" in p["attributes"] for glb in glbs for m in glb.json["meshes"] for p in m["primitives"])
    if painted and unreal.EditorAssetLibrary.does_asset_exist(BASE_MATERIAL):
        _base_material()  # older role instances may already be bound to the generated parent
    if sidecar.get("skeleton"):
        return _import_skinned(bundle, destination), sidecar
    if not sidecar.get("joints") and not sidecar.get("gameplay", {}).get("damage"):
        sockets = _sockets_by_node(glbs[0].nodes(), sidecar.get("attachments", []))
        if set(sockets) - {0}:
            raise ValueError("without moving parts, every attachment point is on the asset's own node")
        sm, _ = _import_mesh(glbs, [0] * len(glbs), f"{destination}/{name}/{name}", sidecar["levels"],
                             sockets.get(0, []), sidecar=sidecar, contract=_contract_json(sidecar))
        return sm, sidecar
    return _import_assembly(glbs, sidecar, f"{destination}/{name}"), sidecar


_CLIP_SETTINGS = "GreenwareClipFullQuaternion"


def _has_clip_codec(clip):
    settings = clip.get_editor_property("bone_compression_settings")
    if not settings or settings != unreal.find_object(clip, _CLIP_SETTINGS):
        return False
    codecs = settings.get_editor_property("codecs")
    return (len(codecs) == 1 and codecs[0] is not None
            and codecs[0].get_class().get_name() == "AnimCompress_BitwiseCompressOnly")


def _preserve_clip(clip):
    """Keep the authored rotations for both authored actions and the diagnostic sweep."""
    name = _CLIP_SETTINGS
    settings = unreal.find_object(clip, name)
    if not settings:
        settings = unreal.AnimBoneCompressionSettings(outer=clip, name=name)
        codec_class = unreal.load_class(None, "/Script/Engine.AnimCompress_BitwiseCompressOnly")
        codec = unreal.new_object(codec_class, outer=settings)
        # ACF_None (0) stores all four quaternion components. Reconstructing W from XYZ can
        # move vertices near a half turn, and Unreal does not expose this enum to Python.
        system = unreal.get_default_object(unreal.SystemLibrary)
        system.call_method("SetBytePropertyByName", (codec, "RotationCompressionFormat", 0))
        settings.set_editor_property("codecs", [codec])
    clip.set_editor_property("bone_compression_settings", settings)
    if not unreal.EditorAssetLibrary.save_loaded_asset(clip):
        raise RuntimeError("Could not save the imported clip's precision settings")


def _contract_json(sidecar: dict) -> str:
    return json.dumps(name_contract(sidecar), sort_keys=True, separators=(",", ":"))


def _set_contract(asset, contract: str) -> None:
    library = unreal.EditorAssetLibrary
    if contract:
        library.set_metadata_tag(asset, UNREAL_TAG, contract)
    else:
        library.remove_metadata_tag(asset, UNREAL_TAG)


def _import_skinned(bundle: AssetInput, destination: str):
    """A skinned asset: Interchange's SkeletalMesh, Skeleton, PhysicsAsset and AnimSequence, the slots bound to
    Greenware's role instances."""
    sidecar, glbs = bundle.sidecar, bundle.levels
    far = len(glbs) > 1
    names = [entry["name"] for entry in glbs[0].json["animations"]]
    versioned = far or bool(sidecar.get("slots")) or len(names) > 1
    helper = getattr(unreal, "GreenwareSkinProbeLibrary", None)
    if far and not hasattr(helper, "set_skin_switch"):
        raise ValueError("Skinned far levels need Greenware Skin Probe 2. See the Unreal importer README "
                         "and enable the matching editor plugin before importing this character.")
    if sidecar.get("slots") and "mesh" not in glbs[0].json["nodes"][0]:
        raise ValueError(f"every group of {sidecar['asset']} is in a swap slot, and Unreal's import needs a mesh of the "
                         "asset's own to carry its skeleton and clip: leave one group, such as the body, out of every "
                         "slot, then build and import again")
    _check_triangles(sidecar["levels"], [sum(len(p["indices"]) // 3 for m in range(len(g.json["meshes"]))
                                             for p in g.primitives(m)) for g in glbs])
    files = {s: [character.level_source(Path(info["file"]), g, s)
                 for info, g in zip(sidecar["levels"][1:], glbs[1:])]
             for s in [None, *[item["name"] for item in sidecar.get("slots", [])]]}
    _base_material()  # marked for skeletal meshes before any role instance on it draws one
    task = unreal.AssetImportTask()
    source = character.interchange_source(Path(sidecar["levels"][0]["file"]), glbs[0],
                                          sidecar.get("attachments", []), bundle.skin_source)
    task.set_editor_property("filename", str(source))
    earlier: list = []
    if versioned:
        # Interchange's reimport over a character's earlier swap-slot meshes gave one mesh and no clip (12 December
        # 2026), so each build of a slotted character is imported into a folder of its own fingerprint. An earlier
        # build's folder is never touched: its placed copies keep it, and the import says so (SWAP_NOTICE_TAG). The
        # same build is reused only when all its recorded parts are intact. A package search cannot see an
        # unsaved placement or tell us who owns the other assets sharing the folder.
        base = f"{destination}/{sidecar['asset']}"
        destination = f"{base}/{sidecar['fingerprint'][:12]}"
        earlier = [m for m in _slotted_builds(base) if not m.get_path_name().startswith(destination + "/")]
        if unreal.EditorAssetLibrary.does_directory_exist(destination):
            kept = _intact_character(destination, sidecar, glbs[0], glbs[1:])
            if kept is not None:
                notice = (f"greenware: {sidecar['asset']} build {sidecar['fingerprint'][:12]} is already imported at "
                          f"{destination} and is kept as it is")
                unreal.log_warning(notice)
                unreal.EditorAssetLibrary.set_metadata_tag(kept, SWAP_NOTICE_TAG, notice)
                return kept
            raise ValueError(f"{destination} is occupied and does not contain one complete matching character. "
                             "Keep the existing folder and import with a new destination, for example "
                             "import_bundle(bundle_dir, destination='/Game/RecoveredCharacters')")
    task.set_editor_property("destination_path", destination)
    task.set_editor_property("automated", True)
    task.set_editor_property("replace_existing", True)
    task.set_editor_property("save", True)
    if sidecar.get("slots"):
        task.set_editor_property("options", _separate_skeletal_meshes())
    unreal.AssetToolsHelpers.get_asset_tools().import_asset_tasks([task])
    paths = [str(p) for p in task.get_editor_property("imported_object_paths") or []]
    made = {p: unreal.EditorAssetLibrary.load_asset(p) for p in paths}
    meshes = [a for a in made.values() if isinstance(a, unreal.SkeletalMesh)]
    clips = [a for a in made.values() if isinstance(a, unreal.AnimSequence)]
    wanted = 1 + len(sidecar.get("slots") or [])
    if len(meshes) != wanted or len(clips) != len(names):
        raise ValueError(f"Unreal's glTF import made {len(meshes)} skeletal meshes and {len(clips)} clips, not "
                         f"{wanted} and {len(names)}" + (f" (pipeline {_SWAP_CHOICE[0]})" if _SWAP_CHOICE else ""))
    by_name = actions.resolve(names, {clip.get_name(): clip for clip in clips})
    for clip in by_name.values():
        _preserve_clip(clip)
    if sidecar.get("slots"):
        skm, swaps = _swap_meshes(meshes, sidecar, glbs[0])
        for mesh in swaps.values():
            _bind_roles(mesh, glbs[0])
            unreal.EditorAssetLibrary.save_loaded_asset(mesh)
        unreal.EditorAssetLibrary.set_metadata_tag(
            skm, SWAP_SLOTS_TAG, json.dumps({name: m.get_path_name() for name, m in swaps.items()}))
        unreal.EditorAssetLibrary.set_metadata_tag(skm, "GreenwareSwapPipeline", _SWAP_CHOICE[0] if _SWAP_CHOICE else "")
    else:
        skm = meshes[0]
        swaps = {}
        if versioned:
            unreal.EditorAssetLibrary.set_metadata_tag(skm, SWAP_SLOTS_TAG, "{}")
    if any(clip.get_editor_property("skeleton") != skm.get_editor_property("skeleton") for clip in clips):
        raise ValueError("An imported animation belongs to a different skeleton")
    _bind_roles(skm, glbs[0])
    # Full-precision UVs, as for a static mesh: the value sets would lose digits in 16 bits. Each swap slot's too.
    editor = unreal.get_editor_subsystem(unreal.SkeletalMeshEditorSubsystem)
    for slot, mesh in [(None, skm), *swaps.items()]:
        for k, source in enumerate(files[slot], start=1):
            if editor.import_lod(mesh, k, str(source)) != k or editor.get_lod_count(mesh) != k + 1:
                raise ValueError(f"Unreal could not add level {k} of {mesh.get_name()}. Check Interchange's log.")
        for k in range(len(glbs)):
            build = editor.get_lod_build_settings(mesh, k)
            precise = _precise_weights(sidecar)
            if (not build.get_editor_property("use_full_precision_u_vs")
                    or precise and not build.get_editor_property("use_high_precision_skin_weights")):
                build.set_editor_property("use_full_precision_u_vs", True)
                if precise:
                    build.set_editor_property("use_high_precision_skin_weights", True)
                editor.set_lod_build_settings(mesh, k, build)
        if not _keeps_weights(editor, mesh, sidecar):
            raise ValueError(f"Unreal did not retain 16-bit skin weights for {mesh.get_name()}")
        if far:
            sizes = screen_sizes(sidecar, mesh.get_bounds().sphere_radius / 100.)
            if not helper.set_skin_switch(mesh, sizes):
                raise ValueError(f"Unreal could not set the distance switches of {mesh.get_name()}")
        unreal.EditorAssetLibrary.save_loaded_asset(mesh)
    character.apply(skm, glbs[0], sidecar)
    if versioned:
        tag = {"fingerprint": sidecar["fingerprint"], "clip": by_name["test"].get_path_name(),
               "actions": {name: seq.get_path_name() for name, seq in by_name.items()},
               "skeleton": skm.get_editor_property("skeleton").get_path_name(),
               "slots": {name: m.get_path_name() for name, m in swaps.items()},
               "source": _slot_source(glbs[0])}
        if far:
            tag["far"] = [_slot_source(g) for g in glbs[1:]]
        unreal.EditorAssetLibrary.set_metadata_tag(skm, SWAP_BUILD_TAG, json.dumps(tag))
    notice = ""
    for old in earlier:
        folder = old.get_path_name().rsplit("/", 1)[0]
        users = _users(folder)
        notice += (f"greenware: {sidecar['asset']} was imported before at {folder}"
                   + (f", and is placed in {', '.join(users)}" if users else "")
                   + f". This build is at {destination}; placed copies keep the earlier character. To move one to "
                   f"this build, set its skeletal mesh, and each swap slot's, to those in {destination}; delete "
                   f"{folder} once nothing uses it.\n")
    if notice:
        unreal.log_warning(notice.rstrip())
    if versioned:
        unreal.EditorAssetLibrary.set_metadata_tag(skm, SWAP_NOTICE_TAG, notice.rstrip())
    unreal.EditorAssetLibrary.save_loaded_asset(skm)
    for path, asset in made.items():
        if isinstance(asset, unreal.MaterialInterface) and not made_by_greenware(asset):
            unreal.EditorAssetLibrary.delete_asset(path.split(".")[0])
    return skm


def _slotted_builds(folder: str) -> list:
    """Every slotted character's own SkeletalMesh (it carries SWAP_SLOTS_TAG) under `folder`."""
    library = unreal.EditorAssetLibrary
    if not library.does_directory_exist(folder):
        return []
    found = []
    for path in library.list_assets(folder, recursive=True):
        mesh = library.load_asset(path)
        if isinstance(mesh, unreal.SkeletalMesh) and library.get_metadata_tag(mesh, SWAP_SLOTS_TAG):
            found.append(mesh)
    return found


def _slot_source(glb) -> str:
    digest = hashlib.sha256(json.dumps(glb.json, sort_keys=True, separators=(",", ":")).encode())
    digest.update(glb.bin)
    return digest.hexdigest()


def _precise_weights(sidecar):
    weights = sidecar["skeleton"].get("weights", {})
    return 16 in weights.get("authored_weight_bits", {}).values()


def _keeps_weights(editor, mesh, sidecar):
    if not _precise_weights(sidecar):
        return True
    return all(editor.get_lod_build_settings(mesh, i).get_editor_property("use_high_precision_skin_weights")
               for i in range(editor.get_lod_count(mesh)))


def _intact_character(folder, sidecar, glb, others=()):
    bodies = _slotted_builds(folder)
    if len(bodies) != 1:
        return None
    body = bodies[0]
    library = unreal.EditorAssetLibrary
    try:
        tag = json.loads(library.get_metadata_tag(body, SWAP_BUILD_TAG) or "{}")
        slots = json.loads(library.get_metadata_tag(body, SWAP_SLOTS_TAG) or "{}")
        if (not isinstance(tag, dict) or not isinstance(slots, dict)
                or tag.get("fingerprint") != sidecar["fingerprint"] or tag.get("source") != _slot_source(glb)
                or tag.get("far", []) != [_slot_source(g) for g in others]
                or tag.get("slots") != slots or set(slots) != {s["name"] for s in sidecar.get("slots", [])}):
            return None
        editor = unreal.get_editor_subsystem(unreal.SkeletalMeshEditorSubsystem)
        if editor.get_lod_count(body) != 1 + len(others) or not _keeps_weights(editor, body, sidecar):
            return None
        skeleton = body.get_editor_property("skeleton")
        if skeleton is None or skeleton.get_path_name() != tag.get("skeleton"):
            return None
        # Interchange places the body-only character's clip in <asset>/SkeletalMeshes.
        # Keep the membership check inside this exact revision's folder.
        local = {str(path) for path in library.list_assets(folder, recursive=True)}
        paths = list(slots.values())
        if len(set(paths)) != len(paths) or body.get_path_name() in paths:
            return None
        expected = [entry["name"] for entry in glb.json["animations"]]
        clips = actions.load_sequences(tag, expected, skeleton, library, unreal.AnimSequence, local)
        if _precise_weights(sidecar) and not all(_has_clip_codec(clip) for clip in clips.values()):
            return None
        for path in paths:
            if path not in local:
                return None
            obj = library.load_asset(path)
            if (not isinstance(obj, unreal.SkeletalMesh) or obj.get_path_name() != path
                    or obj.get_editor_property("skeleton") != skeleton
                    or editor.get_lod_count(obj) != 1 + len(others) or not _keeps_weights(editor, obj, sidecar)):
                return None
    except (KeyError, TypeError, ValueError):
        return None
    return body


def _users(folder: str) -> list:
    """The packages outside `folder` that use anything in it: the levels its placed copies are in."""
    library = unreal.EditorAssetLibrary
    users = set()
    for path in library.list_assets(folder, recursive=True):
        for package in library.find_package_referencers_for_asset(path, False) or []:
            if not str(package).startswith(folder + "/"):
                users.add(str(package))
    return sorted(users)


def animation_clips(skm) -> dict:
    """Get the generated test sweep and each authored action by its Greenware name."""
    library = unreal.EditorAssetLibrary
    metadata = json.loads(library.get_metadata_tag(skm, SWAP_BUILD_TAG) or "{}")
    if "actions" not in metadata:
        return {}
    skeleton = skm.get_editor_property("skeleton")
    names = list(metadata["actions"])
    return actions.load_sequences(metadata, names, skeleton, library, unreal.AnimSequence)


def swap_slot_meshes(skm) -> dict:
    """A slotted character's swap slots (M1-51): each slot's SkeletalMesh, by name, in the order they were named."""
    tag = unreal.EditorAssetLibrary.get_metadata_tag(skm, SWAP_SLOTS_TAG) or "{}"
    return {name: unreal.EditorAssetLibrary.load_asset(path) for name, path in json.loads(tag).items()}


def place_character(skm, location=None, label: str | None = None):
    """Place a character in the open level as one actor (M1-51): its own SkeletalMeshComponent, and for each swap
    slot a SkeletalMeshComponent of the same actor, named for the slot and tagged with it, that follows the body's
    pose (its leader pose component), so one animation moves every slot. Show or hide a slot with its component's
    set_visibility. Returns the actor, the body's component and each slot's component by name."""
    actors = unreal.get_editor_subsystem(unreal.EditorActorSubsystem)
    actor = actors.spawn_actor_from_object(skm, location or unreal.Vector(0, 0, 0))
    if label:
        actor.set_actor_label(label)
    body = actor.get_component_by_class(unreal.SkeletalMeshComponent)
    slots = {}
    meshes = swap_slot_meshes(skm)
    if meshes:
        subobjects = unreal.get_engine_subsystem(unreal.SubobjectDataSubsystem)
        library = unreal.SubobjectDataBlueprintFunctionLibrary
        handles = subobjects.k2_gather_subobject_data_for_instance(actor)
        parent = next(h for h in handles if library.get_object(library.get_data(h)) == body)
        for name, mesh in meshes.items():
            params = unreal.AddNewSubobjectParams(parent_handle=parent, new_class=unreal.SkeletalMeshComponent)
            handle, fail = subobjects.add_new_subobject(params)
            if not library.is_handle_valid(handle):
                raise ValueError(f"Unreal could not add {name}'s component to {actor.get_actor_label()}: {fail}")
            subobjects.rename_subobject(handle, unreal.Text(name))
            comp = library.get_object(library.get_data(handle))
            comp.set_skinned_asset_and_update(mesh) if hasattr(comp, "set_skinned_asset_and_update") \
                else comp.set_skeletal_mesh(mesh)
            comp.set_editor_property("component_tags", [unreal.Name(SWAP_SLOT_COMPONENT_TAG), unreal.Name(name)])
            follow(comp, body)
            slots[name] = comp
    return actor, body, slots


def follow(comp, body) -> None:
    """The slot's component takes the body's pose (its leader pose component), refreshed now."""
    if hasattr(comp, "set_leader_pose_component"):
        comp.set_leader_pose_component(body, True)
    else:  # before Unreal 5.1
        comp.set_master_pose_component(body, True)


def placed_slots(actor) -> dict:
    """A placed character's swap-slot components, by slot name, as place_character made them (after a reopen too)."""
    out = {}
    for comp in actor.get_components_by_class(unreal.SkeletalMeshComponent):
        tags = [str(t) for t in comp.get_editor_property("component_tags")]
        if SWAP_SLOT_COMPONENT_TAG in tags:
            out[tags[tags.index(SWAP_SLOT_COMPONENT_TAG) + 1]] = comp
    return out


SWAP_SLOTS_TAG = "GreenwareSwapSlots"
SWAP_BUILD_TAG = "GreenwareSwapBuild"
SWAP_NOTICE_TAG = "GreenwareImportNotice"
SWAP_SLOT_COMPONENT_TAG = "GreenwareSwapSlot"
_SWAP_CHOICE: list = []
SWAP_SOURCES = ("/Interchange/Pipelines/DefaultGLTFAssetsPipeline", "/Interchange/Pipelines/DefaultAssetsPipeline")
SWAP_COPIED = ("recompute_normals", "recompute_tangents", "use_mikk_t_space", "compute_weighted_normals",
               "use_high_precision_tangent_basis", "use_full_precision_u_vs", "use_backwards_compatible_f16_trunc_u_vs",
               "remove_degenerates", "keep_sections_separate", "vertex_color_import_option", "import_lods")


def _separate_skeletal_meshes():
    """Interchange's own pipeline for a glTF with swap slots (M1-51): each skinned mesh its own SkeletalMesh, all on
    the one Skeleton, rather than combined into one (Interchange's default). A fresh generic pipeline, set to
    DO_NOT_COMBINE, with its mesh settings taken from the glTF default so normals arrive as a plain import has them.
    (Over an earlier import of the same character it still made one mesh and no clip, with either pipeline, measured
    12 December 2026: hence the fresh folder in _import_skinned.)"""
    pipeline = unreal.InterchangeGenericAssetsPipeline()
    source = next((unreal.load_asset(path) for path in SWAP_SOURCES if unreal.EditorAssetLibrary.does_asset_exist(path)),
                  None)
    copied = []
    if source is not None:
        for group in ("common_meshes_properties", "common_skeletal_meshes_and_animations_properties"):
            try:
                theirs, ours = source.get_editor_property(group), pipeline.get_editor_property(group)
            except Exception:  # noqa: BLE001 (an engine without the group)
                continue
            for name in SWAP_COPIED:
                try:
                    value = theirs.get_editor_property(name)
                    if ours.get_editor_property(name) != value:
                        ours.set_editor_property(name, value)
                        copied.append(f"{name}={value}")
                except Exception:  # noqa: BLE001 (not a setting of this group)
                    continue
    # _bind_roles uses the section names and reads the checked GLB images itself. Interchange
    # would add unused copies and reject non-power-of-two maps. Its texture stage runs even
    # with material import disabled, so turn off both on this new pipeline only.
    materials = pipeline.get_editor_property("material_pipeline")
    materials.set_editor_property("import_materials", False)
    materials.get_editor_property("texture_pipeline").set_editor_property("import_textures", False)
    mesh = pipeline.get_editor_property("mesh_pipeline")
    names = [n for n in dir(mesh) if "combine" in n.lower() and "skeletal" in n.lower()]
    if len(names) != 1:
        raise ValueError(f"Interchange's mesh pipeline has no one setting to keep skeletal meshes apart: {names}")
    value = False
    kind = getattr(unreal, "InterchangeCombineSkeletalMeshesBehavior", None)
    if names[0].endswith("_behavior") and kind is not None:  # an enum since about Unreal 5.7
        members = [m for m in dir(kind) if m.isupper()]
        apart = [m for m in members if any(w in m for w in ("SEPARATE", "NONE", "DO_NOT", "DONT", "NEVER", "OFF"))]
        if len(apart) != 1:
            raise ValueError(f"Interchange's {names[0]} offers {members}: no one way to keep skeletal meshes apart")
        value = getattr(kind, apart[0])
    mesh.set_editor_property(names[0], value)
    _SWAP_CHOICE[:] = [f"a fresh generic pipeline with {names[0]}={value}, and from the glTF default {copied}"]
    stack = unreal.InterchangePipelineStackOverride()
    stack.add_pipeline(pipeline)
    return stack


def _swap_meshes(meshes, sidecar: dict, glb):
    """The asset's own SkeletalMesh and each swap slot's, by name (M1-51). Interchange names each one after its
    glTF mesh, which the GLB names after the slot; every one must be on the same Skeleton."""
    slots = [s["name"] for s in sidecar["slots"]]

    def named(mesh):
        name = mesh.get_name()
        return next((s for s in slots if name == s or name.endswith("_" + s) or name == "SK_" + s), None)

    swaps = {named(m): m for m in meshes if named(m) is not None}
    own = [m for m in meshes if named(m) is None]
    if not own and sorted(swaps) == sorted(slots):
        raise ValueError(f"every group of {sidecar['asset']} is in a swap slot, and Unreal's import needs a mesh of the "
                         "asset's own to carry its skeleton and clip: leave one group, such as the body, out of every "
                         "slot, then build and import again")
    if sorted(swaps) != sorted(slots) or len(own) != 1:
        raise ValueError(f"Unreal's glTF import made skeletal meshes {[m.get_name() for m in meshes]}, not one for the "
                         f"asset and one for each of the swap slots {slots}")
    skeletons = {m.get_editor_property("skeleton").get_path_name() for m in meshes}
    if len(skeletons) != 1:
        raise ValueError(f"the swap slots' skeletal meshes are on {len(skeletons)} skeletons, not one: {sorted(skeletons)}")
    return own[0], swaps


def _bind_roles(skm, glb) -> None:
    """Each material slot of a skeletal mesh bound to Greenware's role instance."""
    looks = {m["name"]: m for m in glb.json.get("materials", [])}
    slots = skm.get_editor_property("materials")
    roles = []
    for i in range(len(slots)):
        slot = slots[i]  # a copy: a struct from an array is written back by index
        role = str(slot.get_editor_property("material_slot_name"))
        roles.append(role_material(role, looks.get(role, {}), glb=glb))
        slot.set_editor_property("material_interface", roles[-1])
        slots[i] = slot
    skm.set_editor_property("materials", slots)
    bound = [s.get_editor_property("material_interface") for s in skm.get_editor_property("materials")]
    if [b.get_path_name() if b else None for b in bound] != [r.get_path_name() for r in roles]:
        raise ValueError("the skeletal mesh's slots did not take Greenware's role materials")


def _check_triangles(levels: list, counts: list) -> None:
    """Before any asset changes: each level holds the triangles its sidecar declares."""
    for level, count in zip(levels, counts):
        if level["triangles"] <= 0 or count != level["triangles"]:
            raise ValueError(f"{level['file']} does not match its declared triangle count")


def _import_assembly(glbs, sidecar: dict, folder: str):
    """An asset with moving parts: each node's static mesh, then the Blueprint that assembles them."""
    name = sidecar["asset"]
    nodes = glbs[0].nodes()
    socket_names = {a["node"] for a in sidecar.get("attachments", [])}
    # Only the near GLB carries sockets. The mesh/joint hierarchy has the same order on each level.
    mesh_tree = [(n["name"], n["parent"]) for n in nodes if n["name"] not in socket_names]
    for glb in glbs[1:]:
        if [(n["name"], n["parent"]) for n in glb.nodes()] != mesh_tree:
            raise ValueError("every far level must hold the same mesh and joint nodes")
    _check_triangles(sidecar["levels"], [
        sum(len(p["indices"]) // 3 for n in glb.nodes() if n["mesh"] is not None for p in glb.primitives(n["mesh"]))
        for glb in glbs])
    # Attachment points become sockets on their node's mesh, not components.
    sockets = _sockets_by_node(nodes, sidecar.get("attachments", []))
    keep = [i for i, n in enumerate(nodes) if n["name"] not in socket_names]
    for i in sockets:
        if nodes[i]["mesh"] is None:
            raise ValueError(f"attachment points ride in {nodes[i]['name']}, which has no mesh to hold sockets")
    mesh_levels = {}
    for i in keep:
        label = name if i == 0 else nodes[i]["name"]
        indices = [glb.nodes()[i]["mesh"] for glb in glbs]
        count = next((k for k, mesh in enumerate(indices) if mesh is None), len(indices))
        if any(mesh is not None for mesh in indices[count:]):
            raise ValueError(f"{label}: a mesh cannot reappear after dropping at a far level")
        mesh_levels[i] = indices[:count]
        if nodes[i]["mesh"] is not None:
            existing = unreal.EditorAssetLibrary.load_asset(f"{folder}/{label}") \
                if unreal.EditorAssetLibrary.does_asset_exist(f"{folder}/{label}") else None
            _check_sockets(existing if isinstance(existing, unreal.StaticMesh) else None, sockets.get(i, []))
    shapes = sidecar.get("gameplay", {}).get("collision", [])
    shapes_by_node = {}
    for shape in shapes:
        shapes_by_node.setdefault(shape.get("node"), []).append(shape)
    node_indices = {nodes[i]["name"]: i for i in keep}
    for owner in shapes_by_node.keys() - {None}:
        if not mesh_levels.get(node_indices.get(owner)):
            raise ValueError(f"collider joint {owner} has no mesh to hold collision")
    root_proxies = {}
    if not mesh_levels[0]:
        root_proxies = {"_GreenwareCollider_" + shape["shape"] + "_" + shape["name"]: shape
                        for shape in shapes_by_node.get(None, []) if "name" in shape}
    states = sidecar.get("gameplay", {}).get("damage", [])
    damage = {s["node"]: s["name"] for s in states}
    _check_components(f"{folder}/BP_{name}", {name if i == 0 else nodes[i]["name"] for i in keep},
                      root_proxies, damage, name, bool(mesh_levels[0]))
    # With a meshless frame, one stable package stores mass, surfaces and
    # project tags independently of the initial state and any visibility change.
    data_owner = name if mesh_levels[0] else min(damage, default=None)
    transforms = []
    for node in nodes:
        local = unreal.Transform(location=to_unreal(node["translation"]), rotation=to_unreal_rotation(node["rotation"]))
        parent = node["parent"]
        transforms.append(local if parent is None else unreal.MathLibrary.compose_transforms(local, transforms[parent]))
    static_meshes = []
    cull_cm = {}
    distances = switch_distances(sidecar) if len(glbs) > 1 else []
    for i in keep:
        label = name if i == 0 else nodes[i]["name"]
        indices = mesh_levels[i]
        count = len(indices)
        if not count:
            static_meshes.append(None)
            continue
        if count < len(glbs):
            cull_cm[label] = distances[count - 1] * 100.0
        mesh_side = {**sidecar, "levels": sidecar["levels"][:count]}
        if label == data_owner:
            if "gameplay" in sidecar:
                mesh_side["gameplay"] = {**sidecar["gameplay"],
                                         "collision": shapes_by_node.get(None, []) if i == 0 else []}
        else:
            # A joint mesh owns its authored shapes in mesh-local coordinates. Other gameplay belongs to the root.
            mesh_side["gameplay"] = {"collision": [
                gameplay.in_node_frame(shape, transforms[i]) for shape in shapes_by_node.get(label, [])
            ]}
        sm, _ = _import_mesh(glbs[:count], indices, f"{folder}/{label}",
                             sockets=sockets.get(i, []), sidecar=mesh_side, assembly=True)
        static_meshes.append(sm)
    index = {old: new for new, old in enumerate(keep)}
    tree = [{**nodes[i], "parent": index.get(nodes[i]["parent"])} for i in keep]
    return _blueprint(f"{folder}/BP_{name}", name, tree, static_meshes,
                      {j["node"]: j for j in sidecar.get("joints", [])}, cull_cm, root_proxies,
                      _contract_json(sidecar), damage)


def damage_pieces(actor):
    """The same tags a game Blueprint can read from its static mesh components."""
    return {str(tag).split(":", 1)[1]: comp
            for comp in actor.get_components_by_class(unreal.StaticMeshComponent)
            for tag in comp.get_editor_property("component_tags") if str(tag).startswith("greenware_damage:")}


def set_damage(actor, state: str):
    pieces = damage_pieces(actor)
    if state not in pieces:
        raise ValueError(f"Unknown damage state {state}. Use a name from gameplay.damage")
    for name, component in pieces.items():
        component.set_visibility(name == state, False)
        component.set_hidden_in_game(name != state, False)


def _components(bp) -> dict:
    """The Blueprint's components by name: (handle, parent's name, whether Greenware made it for a moving part)."""
    sds = unreal.get_engine_subsystem(unreal.SubobjectDataSubsystem)
    lib = unreal.SubobjectDataBlueprintFunctionLibrary
    out = {}
    for handle in sds.k2_gather_subobject_data_for_blueprint(bp):
        data = lib.get_data(handle)
        comp = lib.get_object(data)
        if not isinstance(comp, unreal.ActorComponent):
            continue  # the actor itself
        parent = str(lib.get_variable_name(lib.get_data(lib.get_parent_handle(data))))
        moving = any(str(t).startswith(("greenware_joint:", "greenware_damage:", gameplay.COMPONENT_TAG))
                    for t in comp.get_editor_property("component_tags"))
        out[str(lib.get_variable_name(data))] = (handle, parent, moving)
    return out


def _stale(components: dict, labels: set) -> set:
    """Greenware-owned components that the bundle no longer has."""
    return {n for n, (_, _, owned) in components.items() if owned and n not in labels}


def _check_components(path: str, labels: set, root_proxies: dict, damage: dict, root: str, has_mesh: bool) -> None:
    """Before any asset changes: no component of the project's own sits under one of Greenware's that this
    reimport would remove."""
    if not unreal.EditorAssetLibrary.does_asset_exist(path):
        return
    bp = unreal.EditorAssetLibrary.load_asset(path)
    if not isinstance(bp, unreal.Blueprint):
        raise ValueError(f"{path} already contains a different asset type")
    components = _components(bp)
    lib = unreal.SubobjectDataBlueprintFunctionLibrary
    names = {label.casefold(): label for label in components}
    for label, state in damage.items():
        existing = names.get(label.casefold())
        if existing is None:
            continue
        comp = lib.get_object(lib.get_data(components[existing][0]))
        tags = [str(tag) for tag in comp.get_editor_property("component_tags")]
        if (existing != label or "greenware_damage:" + state not in tags
                or not isinstance(comp, unreal.StaticMeshComponent)):
            raise ValueError(f"the project's component {existing} conflicts with damage state {state}. "
                             "Keep the current placement and rename the new state or import separately")
    if damage and root in components:
        comp = lib.get_object(lib.get_data(components[root][0]))
        if isinstance(comp, unreal.StaticMeshComponent) != has_mesh:
            raise ValueError("the revised frame changes the root component type. Keep the original frame "
                             "or import the new variant as a separate asset")
    proxy_names = set()
    for label, shape in root_proxies.items():
        existing = names.get(label.casefold())
        if existing is None:
            continue
        comp = lib.get_object(lib.get_data(components[existing][0]))
        expected = (gameplay.COMPONENT_TAG + shape["name"]).casefold()
        if expected not in [str(tag).casefold() for tag in comp.get_editor_property("component_tags")]:
            raise ValueError(
                f"the project's component {existing} conflicts with collider {shape['name']}; rename one of them"
            )
        proxy_names.add(existing)
    labels = labels | root_proxies.keys() | proxy_names
    stale = _stale(components, labels)
    for name, (_, parent, moving) in sorted(components.items()):
        if moving or name in labels:
            continue
        seen = set()
        while parent in components and parent not in seen:
            seen.add(parent)
            if parent in stale:
                raise ValueError(f"the project's component {name} is under {parent}, a moving part this revision "
                                 f"no longer has; move {name} elsewhere in {path.rsplit('/', 1)[-1]} first")
            parent = components[parent][1]


def _blueprint(path: str, name: str, nodes: list, static_meshes: list, joints: dict, cull_cm: dict,
               root_proxies: dict, contract: str, damage: dict):
    """BP_<asset>: one component per node, attached as the nodes are, each at its node's place at rest. On a
    reimport the components are found by name, updated and attached as the nodes now are, so placed actors
    follow, and Greenware's components for moving parts the bundle no longer has are removed."""
    sds = unreal.get_engine_subsystem(unreal.SubobjectDataSubsystem)
    lib = unreal.SubobjectDataBlueprintFunctionLibrary
    if unreal.EditorAssetLibrary.does_asset_exist(path):
        bp = unreal.EditorAssetLibrary.load_asset(path)
        if not isinstance(bp, unreal.Blueprint):
            raise ValueError(f"{path} already contains a different asset type")
    else:
        factory = unreal.BlueprintFactory()
        factory.set_editor_property("parent_class", unreal.Actor)
        folder, asset = path.rsplit("/", 1)
        bp = unreal.AssetToolsHelpers.get_asset_tools().create_asset(asset, folder, None, factory)
    handles = sds.k2_gather_subobject_data_for_blueprint(bp)
    root = handles[0]
    by_name = {str(lib.get_variable_name(lib.get_data(h))): h for h in handles}
    made = []
    for i, node in enumerate(nodes):
        label = name if i == 0 else node["name"]
        kind = unreal.StaticMeshComponent if static_meshes[i] is not None else unreal.SceneComponent
        handle = by_name.get(label)
        if handle is None:
            handle, fail = sds.add_new_subobject(unreal.AddNewSubobjectParams(
                parent_handle=root if i == 0 else made[node["parent"]], new_class=kind, blueprint_context=bp))
            if str(fail):
                raise RuntimeError(f"could not add the component {label}: {fail}")
            sds.rename_subobject(handle, unreal.Text(label))
        elif i > 0:
            parent = made[node["parent"]]
            now = lib.get_parent_handle(lib.get_data(handle))
            if str(lib.get_variable_name(lib.get_data(now))) != str(lib.get_variable_name(lib.get_data(parent))):
                # A Blueprint's reparent needs a preview actor: the class's default object serves; the
                # relative place is set again below.
                if not sds.reparent_subobject(unreal.ReparentSubobjectParams(
                        new_parent_handle=parent, blueprint_context=bp,
                        actor_preview_context=bp.generated_class().get_default_object()), handle):
                    raise RuntimeError(f"could not attach the component {label} to its new parent")
        made.append(handle)
        comp = lib.get_object(lib.get_data(handle))
        if static_meshes[i] is not None:
            comp.set_editor_property("static_mesh", static_meshes[i])
            had_cull = "greenware_far_cull" in [str(t) for t in comp.get_editor_property("component_tags")]
            if label in cull_cm or had_cull:
                comp.set_editor_property("ld_max_draw_distance", cull_cm.get(label, 0.0))
        if i > 0:
            comp.set_editor_property("relative_location", to_unreal(node["translation"]))
            comp.set_editor_property("relative_rotation", to_unreal_rotation(node["rotation"]))
        joint = joints.get(node["name"]) if i > 0 else None
        tags = [str(t) for t in comp.get_editor_property("component_tags")
                if not str(t).startswith(("greenware_joint:", "greenware_axis:", "greenware_limits:",
                                          "greenware_damage:", "greenware_far_cull"))]
        if joint:
            tags.extend(joint_tags(joint))
        if label in damage:
            visible = label == next(iter(damage))
            comp.set_visibility(visible, False)
            comp.set_hidden_in_game(not visible, False)
            comp.set_collision_enabled(unreal.CollisionEnabled.NO_COLLISION)
            tags.append("greenware_damage:" + damage[label])
        if label in cull_cm:
            tags.append("greenware_far_cull")
        comp.set_editor_property("component_tags", [unreal.Name(t) for t in tags])
    handles_by_name = {label.casefold(): handle for label, handle in by_name.items()}
    proxy_names = set()
    for label, proxy in root_proxies.items():
        handle = handles_by_name.get(label.casefold())
        kind = unreal.BoxComponent if proxy["shape"] == "box" else unreal.CapsuleComponent
        if handle is None:
            handle, fail = sds.add_new_subobject(unreal.AddNewSubobjectParams(
                parent_handle=made[0], new_class=kind, blueprint_context=bp))
            if str(fail):
                raise RuntimeError(f"could not add the collider {proxy['name']}: {fail}")
            sds.rename_subobject(handle, unreal.Text(label))
        actual = str(lib.get_variable_name(lib.get_data(handle)))
        if actual.casefold() != label.casefold():
            raise RuntimeError(f"could not name the collider {proxy['name']}; the component is named {actual}")
        proxy_names.add(actual)
        comp = lib.get_object(lib.get_data(handle))
        if not isinstance(comp, kind):
            raise RuntimeError(f"component {label} conflicts with the collider {proxy['name']}")
        gameplay.set_shape_component(comp, proxy)
    components = _components(bp)
    labels = {name if i == 0 else node["name"] for i, node in enumerate(nodes)} | proxy_names
    stale = _stale(components, labels)
    if stale and sds.delete_subobjects(root, [components[n][0] for n in sorted(stale)], bp) != len(stale):
        raise RuntimeError(f"could not remove the components {sorted(stale)}")
    unreal.BlueprintEditorLibrary.compile_blueprint(bp)
    _set_contract(bp, contract)
    if not unreal.EditorAssetLibrary.save_loaded_asset(bp, only_if_is_dirty=False):
        raise RuntimeError("could not save the Blueprint")
    return bp


_PADDING_TAG = "GreenwareSwitchBounds"
_EXTENSIONS = ("negative_bounds_extension", "positive_bounds_extension")


def _extensions(sm):
    return [[v.x, v.y, v.z] for v in (sm.get_editor_property(k) for k in _EXTENSIONS)]


def _set_extensions(sm, values, tag):
    for key, xyz in zip(_EXTENSIONS, values):
        sm.set_editor_property(key, unreal.Vector(*xyz))
    library = unreal.EditorAssetLibrary
    if tag:
        library.set_metadata_tag(sm, _PADDING_TAG, tag)
    else:
        library.remove_metadata_tag(sm, _PADDING_TAG)


def _assembly_bounds(sm, sidecar, assembly):
    """UE separates adjacent screen thresholds by 0.0001. A tiny moving part
    can need a larger culling sphere to represent the assembly's distances.
    Leave vertices, collision and the centre untouched. Only undo padding
    from a previous import when the project kept our exact settings."""
    tag = unreal.EditorAssetLibrary.get_metadata_tag(sm, _PADDING_TAG)
    if tag:
        old = json.loads(tag)
        if _extensions(sm) == old["applied"]:
            _set_extensions(sm, old["original"], None)
        else:
            unreal.EditorAssetLibrary.remove_metadata_tag(sm, _PADDING_TAG)
    # A formerly moving asset can reuse the root mesh as a single static
    # model. Clear its generated padding even when it has no switches left.
    if not assembly or len(sidecar["levels"]) < 3:
        return
    per_metre = screen_sizes(sidecar, 1.0)[1:]
    gap = min(a-b for a, b in zip(per_metre, per_metre[1:]))
    if gap <= 0:
        raise ValueError("Assembly switch distances must increase. Rebuild the far levels.")
    # Leave a small margin for the editor's float storage.
    radius_cm = .00010001 * 100 / gap
    bounds = sm.get_bounds()
    if bounds.sphere_radius >= radius_cm:
        return
    # With an extension Unreal takes the box's half-diagonal as the radius.
    # Solve sum((extent[i]+pad)**2) = radius_cm**2 with the same pad on both sides.
    extent = bounds.box_extent
    half = (extent.x, extent.y, extent.z)
    mean = sum(half) / 3
    extra = max(0., radius_cm**2 - sum(x*x for x in half))
    pad_cm = max(.0001, math.sqrt(mean*mean + extra/3) - mean)
    original = _extensions(sm)
    _set_extensions(sm, [[x + pad_cm for x in row] for row in original], None)
    unreal.EditorAssetLibrary.set_metadata_tag(sm, _PADDING_TAG, json.dumps({
        "original": original, "applied": _extensions(sm)}))


def _set_switch(sm, sidecar: dict | None, assembly=False) -> None:
    """With far levels, each LOD's screen size from the sidecar's pixel rule (greenware_switch). Setting them
    turns Unreal's own screen-size reckoning off, and a level copy does not carry them, so they are set again
    after every import."""
    _assembly_bounds(sm, sidecar, assembly)
    if sidecar is None or len(sidecar["levels"]) < 2:
        return
    sizes = screen_sizes(sidecar, sm.get_bounds().sphere_radius / 100.0)
    editor = unreal.get_editor_subsystem(unreal.StaticMeshEditorSubsystem)
    if not editor.set_lod_screen_sizes(sm, sizes):
        raise RuntimeError("could not set the far levels' screen sizes")
    if assembly and not all(math.isclose(x, y, rel_tol=1e-5) for x, y in
                            zip(sizes, editor.get_lod_screen_sizes(sm), strict=True)):
        raise RuntimeError(f"Unreal rounded the switch distances of {sm.get_name()}. Space the far levels farther apart.")


def _import_mesh(glbs, mesh_indices: list, asset_path: str, levels: list | None = None, sockets=(),
                 sidecar: dict | None = None, contract: str | None = None, assembly=False):
    """Import or reimport one static mesh from one mesh in each level, with Greenware's sockets `sockets`; with
    `levels`, check each level's triangles first; with the sidecar, set its far levels' screen sizes. Returns
    (the mesh, its DynamicMeshes)."""
    previous = None
    if unreal.EditorAssetLibrary.does_asset_exist(asset_path):
        previous = unreal.EditorAssetLibrary.load_asset(asset_path)
        if not isinstance(previous, unreal.StaticMesh):
            raise ValueError(f"{asset_path} already contains a different asset type")
    _check_sockets(previous, list(sockets))

    # Component material overrides are indexed by slot. Retain those indices across revisions.
    materials = list(previous.static_materials) if previous else []
    slots = [str(m.material_slot_name) for m in materials]
    gl_materials = {}
    gl_owners = {}
    meshes = []
    for glb, mesh_index in zip(glbs, mesh_indices):
        for material in glb.json.get("materials", []):
            if material["name"] not in gl_materials:
                gl_materials[material["name"]] = material
                gl_owners[material["name"]] = glb
        meshes.append(_level_mesh(glb, slots, mesh_index))
    if levels is not None:
        _check_triangles(levels, [mesh.get_triangle_count() for mesh in meshes])
    # A slot holding a role instance Greenware made follows the bundle (a material that becomes a sheet's
    # turns two-sided), as does an empty one, whose material was deleted (M1-12). Any other material in a slot is the
    # project's and stays, even under Roles.
    for i, kept in enumerate(materials):
        role, current = str(kept.material_slot_name), kept.material_interface
        if role in gl_materials and (current is None or made_by_greenware(current)):
            fresh = role_material(role, gl_materials[role], glb=gl_owners[role])
            if current is None or fresh.get_path_name() != current.get_path_name():
                materials[i] = unreal.StaticMaterial(material_interface=fresh, material_slot_name=role)
    for role in slots[len(materials):]:
        materials.append(unreal.StaticMaterial(
            material_interface=role_material(role, gl_materials[role], glb=gl_owners[role]),
            material_slot_name=role,
        ))

    if previous is None:
        sm = _create_mesh(meshes, asset_path)
        _configure(sm, materials)
        _set_sockets(sm, list(sockets))
        _set_switch(sm, sidecar, assembly)
        if sidecar is not None:
            gameplay.apply(sm, sidecar)
        if contract is not None:
            _set_contract(sm, contract)
        _save_mesh(sm)
    else:
        staged = _stage_mesh(meshes, materials)
        backup = unreal.SystemLibrary.duplicate_object(previous, staged.get_outermost(),
                                                      f"GreenwareBackup_{uuid4().hex}")
        if backup is None:
            raise RuntimeError("could not back up the existing static mesh")
        before = _socket_state(previous)
        sizes = [float(s) for s in unreal.get_editor_subsystem(unreal.StaticMeshEditorSubsystem)
                 .get_lod_screen_sizes(previous)]
        played = gameplay.state(previous)
        previous_tag = unreal.EditorAssetLibrary.get_metadata_tag(previous, _PADDING_TAG)
        extensions = _extensions(previous) if assembly or previous_tag else None
        before_contract = unreal.EditorAssetLibrary.get_metadata_tag(previous, UNREAL_TAG) if contract is not None else None
        try:
            _replace_levels(previous, staged)
            _set_sockets(previous, list(sockets))
            _set_switch(previous, sidecar, assembly)
            if sidecar is not None:
                gameplay.apply(previous, sidecar)
            if contract is not None:
                _set_contract(previous, contract)
            _save_mesh(previous)
        except Exception:
            # Unreal writes the package only after the native copy succeeds. Restore the live mesh too: its
            # levels, its sockets, its screen sizes (which a level copy does not carry), and its collision,
            # mass and gameplay tags.
            _replace_levels(previous, backup)
            _set_sockets(previous, before)
            if extensions is not None:
                _set_extensions(previous, extensions, previous_tag)
            unreal.get_editor_subsystem(unreal.StaticMeshEditorSubsystem).set_lod_screen_sizes(previous, sizes)
            gameplay.restore(previous, played, backup)
            if before_contract is not None:
                _set_contract(previous, before_contract)
            raise
        sm = previous
    return sm, meshes
