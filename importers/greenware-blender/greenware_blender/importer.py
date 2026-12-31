"""Bring a Greenware bundle into Blender: every level, the UV sets at full precision, the materials by role.

Standard library and bpy only; the GLBs are read by greenware_glb, not by Blender's glTF add-on, so
every option is Greenware's own. glTF (x, y, z) metres becomes Blender (x, -z, y) metres: the program's
own frame, Z up.

A moving part (a slide or a hinge) arrives as a child object of its parent's object, its origin at the
joint, with the joint in its `greenware_joint` property: kind, the axis in the object's own frame, and the
limits in the bundle's units (metres for a slide, degrees for a hinge, right-handed about the axis).

An attachment point arrives as an empty, socket_<name>, a child of the object its part rides in, drawn as
arrows along its own axes, with `greenware_attachment` holding its name, role and part.

Collision and gameplay data (M0-19): Blender has no game physics of its own, so each collision shape arrives as
an object carrying it, never rendered, in a child collection, <asset>_collision (outside the asset's own
objects, which the import transaction checks against the GLB): a box a wire mesh of its eight corners turned
with it, a capsule an empty whose own Z lies along it, a hull a wire mesh of its corners and their convex hull.
Each holds `greenware_collision` (its group, kind and sizes) and its group's surface. The asset's collection
holds the surface names, the mass and the project's own data as `greenware_surface`, `greenware_mass_kg` and
`greenware_project` (JSON).
"""
from __future__ import annotations

import hashlib
import json
import tempfile
from pathlib import Path

import bpy
import bmesh
from mathutils import Matrix, Quaternion, Vector

from .greenware_failed import check_values, refuse_failed
from .greenware_glb import read_glb  # the package's own copies of importers/shared (scripts/package_importers.py)
from .greenware_roles import gltf_role, look_key, role_material_name, texture_bytes
from .greenware_switch import switch_distances

IMPORTER = "greenware-blender 0.0.0"


def _to_blender(v):
    return (v[0], -v[2], v[1])


def _made_for(mat) -> tuple | None:
    """The role and sidedness Greenware made a material for, or None for a material it did not make (the
    project's, or one from before the importer tagged them)."""
    if "greenware_role" not in mat:
        return None
    return str(mat["greenware_role"]), bool(mat.get("greenware_two_sided", False))


def _role_conflict(role: str, two_sided: bool) -> str | None:
    """Why this request cannot use the material under its name: Greenware made that one for another request."""
    name = role_material_name(role, two_sided)
    mat = bpy.data.materials.get(name)
    made = None if mat is None else _made_for(mat)
    if made is None or made == (role, two_sided):
        return None
    sides = {False: "one-sided", True: "two-sided"}
    return (f"the material {name} was made for role {made[0]!r}, {sides[made[1]]}, but role {role!r}, "
            f"{sides[two_sided]}, is named {name} now: rename or remove that material to import")


def _paint_material(mat):
    """Multiply the role colour (or base texture) by linear vertex paint on objects carrying that layer."""
    tree = mat.node_tree
    bsdf = tree.nodes.get("Principled BSDF") if tree is not None else None
    if bsdf is None or any(n.type == "VERTEX_COLOR" and n.layer_name == "COLOR_0" for n in tree.nodes):
        return
    base = bsdf.inputs["Base Color"]
    paint = tree.nodes.new("ShaderNodeVertexColor")
    paint.layer_name = "COLOR_0"
    present = tree.nodes.new("ShaderNodeAttribute")
    present.attribute_name = "greenware_has_color"
    mix = tree.nodes.new("ShaderNodeMixRGB")
    mix.blend_type = "MULTIPLY"
    if base.is_linked:
        src = base.links[0].from_socket
        tree.links.remove(base.links[0])
        tree.links.new(src, mix.inputs[1])
    else:
        mix.inputs[1].default_value = base.default_value
    tree.links.new(present.outputs["Fac"], mix.inputs[0])
    tree.links.new(paint.outputs["Color"], mix.inputs[2])
    tree.links.new(mix.outputs[0], base)


def _embedded_image(glb, tex_info: dict | None, *, colorspace: str):
    """Load an embedded glTF texture from the GLB binary chunk as a packed Blender Image, deduplicated by SHA-256."""
    if glb is None or not tex_info:
        return None
    raw = texture_bytes(glb, tex_info)
    digest = hashlib.sha256(raw).hexdigest()[:16]
    name = f"greenware_tex_{digest}_{colorspace.lower()}"
    image = bpy.data.images.get(name)
    if image is None:
        with tempfile.TemporaryDirectory(prefix="gw-tex-") as tmp:
            png_path = Path(tmp) / f"{name}.png"
            png_path.write_bytes(raw)
            image = bpy.data.images.load(str(png_path), check_existing=False)
            image.name = name
            image.pack()
        image.colorspace_settings.name = colorspace
    return image


def _occlusion_group():
    """Reuse a compatible glTF settings group without changing a project's existing nodes."""
    name = "glTF Material Output"
    for group in bpy.data.node_groups:
        if group.name.split(".")[0] != name or group.bl_idname != "ShaderNodeTree":
            continue
        for item in group.interface.items_tree:
            if (item.item_type == "SOCKET" and item.in_out == "INPUT"
                    and item.name == "Occlusion" and item.socket_type == "NodeSocketFloat"):
                return group
    group = bpy.data.node_groups.new(name, "ShaderNodeTree")
    socket = group.interface.new_socket(name="Occlusion", in_out="INPUT", socket_type="NodeSocketFloat")
    socket.default_value = 1.0
    return group


def _surface_detail(tree, bsdf, glb, material):
    """Normal affects the shader. Occlusion stays available in the glTF settings socket."""
    uv = tree.nodes.new("ShaderNodeUVMap")
    uv.uv_map = "UV0"
    uv.location = (-1480, -640)

    def sample(info, y):
        if info.get("texCoord", 0) != 0:
            raise ValueError("Greenware surface maps require UV0")
        node = tree.nodes.new("ShaderNodeTexImage")
        node.image = _embedded_image(glb, info, colorspace="Non-Color")
        node.location = (-1250, y)
        tree.links.new(uv.outputs["UV"], node.inputs["Vector"])
        return node.outputs["Color"]

    if "normalTexture" in material:
        info = material["normalTexture"]
        # The imported UV layer negates V. Blender recomputes its bitangent
        # from that layer, so it points up the picture as glTF's does.
        # glTF scales tangent XY before normalization. Blender Strength
        # interpolates towards the patch normal for values below one.
        decode = tree.nodes.new("ShaderNodeVectorMath")
        decode.operation = "MULTIPLY_ADD"
        decode.label = "Tangent from UV0"
        decode.location = (-960, -390)
        decode.inputs[1].default_value = (1., 1., 1.)
        decode.inputs[2].default_value = (-.5, -.5, -.5)
        tree.links.new(sample(info, -390), decode.inputs[0])
        amount = tree.nodes.new("ShaderNodeValue")
        amount.location = (-1170, -690)
        amount.label = "Normal Scale"
        amount.outputs[0].default_value = float(info.get("scale", 1.0))
        scale = tree.nodes.new("ShaderNodeCombineXYZ")
        scale.location = (-960, -670)
        tree.links.new(amount.outputs[0], scale.inputs["X"])
        tree.links.new(amount.outputs[0], scale.inputs["Y"])
        scale.inputs["Z"].default_value = 1.
        encode = tree.nodes.new("ShaderNodeVectorMath")
        encode.operation = "MULTIPLY_ADD"
        encode.label = "Scale XY"
        encode.location = (-740, -390)
        tree.links.new(decode.outputs["Vector"], encode.inputs[0])
        tree.links.new(scale.outputs["Vector"], encode.inputs[1])
        encode.inputs[2].default_value = (.5, .5, .5)
        normal = tree.nodes.new("ShaderNodeNormalMap")
        normal.location = (-510, -390)
        normal.space, normal.uv_map = "TANGENT", "UV0"
        normal.inputs["Strength"].default_value = 1.0
        tree.links.new(encode.outputs["Vector"], normal.inputs["Color"])
        tree.links.new(normal.outputs["Normal"], bsdf.inputs["Normal"])

    if "occlusionTexture" in material:
        info = material["occlusionTexture"]
        split = tree.nodes.new("ShaderNodeSeparateColor")
        split.location = (-920, -870)
        tree.links.new(sample(info, -870), split.inputs["Color"])
        # Principled has no direct ambient-occlusion input. Store the standard
        # mix(1, R, strength) graph without darkening directly lit colour.
        strength = tree.nodes.new("ShaderNodeMix")
        strength.location = (-690, -870)
        strength.label = "Occlusion Strength"
        strength.data_type = "RGBA"
        strength.blend_type = "MIX"
        strength.inputs["Factor"].default_value = float(info.get("strength", 1.0))
        strength.inputs[6].default_value = (1., 1., 1., 1.)
        tree.links.new(split.outputs["Red"], strength.inputs[7])
        settings = tree.nodes.new("ShaderNodeGroup")
        settings.location = (-440, -870)
        settings.node_tree = _occlusion_group()
        tree.links.new(strength.outputs[2], settings.inputs["Occlusion"])


def _material(role: str, gl: dict, painted: bool = False, glb=None, *, scene=False):
    """The role's material for this request, made once and reused by every import. One already in the file under
    that name is used as it is: Greenware's own, or the project's, which binds a role by making that material
    (and a leaf from before roles had a material for each sidedness). Each role and sidedness has its own name
    (greenware_roles), so a one-sided and a two-sided request never share a material."""
    two_sided = bool(gl.get("doubleSided", False))
    name = role_material_name(role, two_sided)
    mat = bpy.data.materials.get(name)
    look = look_key(glb, gl)
    if "normalTexture" in gl:
        # A material made by Greenware 0.1.7 or earlier turns the map's green over.
        look = hashlib.sha256(f"green up {look}".encode()).hexdigest()
    detailed = "normalTexture" in gl or "occlusionTexture" in gl
    variant = False
    if mat is not None and _made_for(mat) == (role, two_sided):
        # A new import keeps the old placement intact. Reuse an earlier variant only if
        # both role and authored defaults match, including embedded map bytes.
        previous = mat.get("greenware_look")
        if scene or (previous != look and (previous or "emissiveFactor" in gl or detailed)):
            variant = True
            mat = next((m for m in bpy.data.materials if _made_for(m) == (role, two_sided)
                        and m.get("greenware_look") == look), None)
    if mat is not None:
        problem = _role_conflict(role, two_sided)
        if problem:
            raise ValueError(problem)
    else:
        mat = bpy.data.materials.new(name)
        if mat.name != name and not (scene or variant):  # Blender renamed it unexpectedly
            kept = mat.name
            bpy.data.materials.remove(mat)
            raise ValueError(f"Blender named role {role!r}'s material {kept}, not {name}")
        mat["greenware_two_sided"] = two_sided  # the request it was made for
        pbr = gl.get("pbrMetallicRoughness", {})
        factor = list(pbr.get("baseColorFactor", [0.8, 0.8, 0.8, 1.0]))
        metallic = float(pbr.get("metallicFactor", 0.0))
        roughness = float(pbr.get("roughnessFactor", 0.5))
        mat.diffuse_color = factor
        mat.metallic = metallic
        mat.roughness = roughness
        mat.use_nodes = True
        tree = mat.node_tree
        bsdf = tree.nodes.get("Principled BSDF")
        if bsdf is not None:
            bsdf.inputs["Base Color"].default_value = factor
            bsdf.inputs["Metallic"].default_value = metallic
            bsdf.inputs["Roughness"].default_value = roughness
            if detailed:
                _surface_detail(tree, bsdf, glb, gl)
            if "emissiveFactor" in gl:
                ext = gl.get("extensions", {}).get("KHR_materials_emissive_strength", {})
                bsdf.inputs["Emission Color"].default_value = [*gl["emissiveFactor"], 1.0]
                bsdf.inputs["Emission Strength"].default_value = ext.get("emissiveStrength", 1.0)
            base_img = _embedded_image(glb, pbr.get("baseColorTexture"), colorspace="sRGB")
            base_tex_node = None
            if base_img is not None:
                base_tex_node = tree.nodes.new("ShaderNodeTexImage")
                base_tex_node.image = base_img
                if any(abs(c - 1.0) > 1e-6 for c in factor[:3]):
                    tint = tree.nodes.new("ShaderNodeMixRGB")
                    tint.blend_type = "MULTIPLY"
                    tint.inputs[0].default_value = 1.0
                    tint.inputs[2].default_value = factor
                    tree.links.new(base_tex_node.outputs["Color"], tint.inputs[1])
                    tree.links.new(tint.outputs[0], bsdf.inputs["Base Color"])
                else:
                    tree.links.new(base_tex_node.outputs["Color"], bsdf.inputs["Base Color"])
            mr_img = _embedded_image(glb, pbr.get("metallicRoughnessTexture"), colorspace="Non-Color")
            if mr_img is not None:
                mr_node = tree.nodes.new("ShaderNodeTexImage")
                mr_node.image = mr_img
                sep = tree.nodes.new("ShaderNodeSeparateColor")
                tree.links.new(mr_node.outputs["Color"], sep.inputs["Color"])
                if abs(roughness - 1.0) > 1e-6:
                    mul_r = tree.nodes.new("ShaderNodeMath")
                    mul_r.operation = "MULTIPLY"
                    mul_r.inputs[1].default_value = roughness
                    tree.links.new(sep.outputs["Green"], mul_r.inputs[0])
                    tree.links.new(mul_r.outputs[0], bsdf.inputs["Roughness"])
                else:
                    tree.links.new(sep.outputs["Green"], bsdf.inputs["Roughness"])
                if abs(metallic - 1.0) > 1e-6:
                    mul_m = tree.nodes.new("ShaderNodeMath")
                    mul_m.operation = "MULTIPLY"
                    mul_m.inputs[1].default_value = metallic
                    tree.links.new(sep.outputs["Blue"], mul_m.inputs[0])
                    tree.links.new(mul_m.outputs[0], bsdf.inputs["Metallic"])
                else:
                    tree.links.new(sep.outputs["Blue"], bsdf.inputs["Metallic"])
            alpha_mode = gl.get("alphaMode", "OPAQUE")
            if alpha_mode == "MASK":
                cutoff = float(gl.get("alphaCutoff", 0.5))
                if base_tex_node is not None:
                    alpha_out = base_tex_node.outputs["Alpha"]
                    if abs(factor[3] - 1.0) > 1e-6:
                        mul_a = tree.nodes.new("ShaderNodeMath")
                        mul_a.operation = "MULTIPLY"
                        mul_a.inputs[1].default_value = factor[3]
                        tree.links.new(alpha_out, mul_a.inputs[0])
                        alpha_out = mul_a.outputs[0]
                    cmp = tree.nodes.new("ShaderNodeMath")
                    cmp.operation = "GREATER_THAN"
                    cmp.inputs[1].default_value = cutoff
                    tree.links.new(alpha_out, cmp.inputs[0])
                    tree.links.new(cmp.outputs[0], bsdf.inputs["Alpha"])
                else:
                    bsdf.inputs["Alpha"].default_value = 1.0 if factor[3] >= cutoff else 0.0
            elif alpha_mode == "BLEND":
                if base_tex_node is not None:
                    alpha_out = base_tex_node.outputs["Alpha"]
                    if abs(factor[3] - 1.0) > 1e-6:
                        mul_a = tree.nodes.new("ShaderNodeMath")
                        mul_a.operation = "MULTIPLY"
                        mul_a.inputs[1].default_value = factor[3]
                        tree.links.new(alpha_out, mul_a.inputs[0])
                        alpha_out = mul_a.outputs[0]
                    tree.links.new(alpha_out, bsdf.inputs["Alpha"])
                else:
                    bsdf.inputs["Alpha"].default_value = factor[3]
        mat["greenware_role"] = role
        mat["greenware_look"] = look
        # glTF draws one side unless a material is doubleSided; Blender draws both unless told
        mat.use_backface_culling = not two_sided
    if painted and _made_for(mat) is not None:
        _paint_material(mat)
    return mat


def _local_matrix(node: dict) -> Matrix:
    """A node's place and turn relative to its parent, from glTF's frame into Blender's."""
    x, y, z, w = node["rotation"]
    gl = Quaternion((w, x, y, z)).to_matrix().to_4x4()
    gl.translation = node["translation"]
    c = Matrix(((1, 0, 0, 0), (0, 0, -1, 0), (0, 1, 0, 0), (0, 0, 0, 1)))  # glTF -> Blender
    return c @ gl @ c.inverted()


def skin_joints(glb) -> set:
    """The nodes a level's skin uses as bones (M0-20): they become an armature's bones, not objects."""
    return {j for s in glb.json.get("skins") or [] for j in s.get("joints", [])}


def slot_nodes(glb) -> set:
    """The nodes past the root that hold a skinned mesh: each swap slot's (M1-51), a root of the GLB's scene."""
    return {i for i, n in enumerate(glb.json.get("nodes") or []) if i and "skin" in n and "mesh" in n}


def _level_objects(name: str, glb, level: int, joints: dict, attachments: dict | None = None, *, shared=None,
                   side=None, geometry_only=False) -> list:
    """The level's objects, a parent before its children: the asset's root, each moving part's node, then each
    attachment point's empty. A skin's bones are not objects: _rig makes them."""
    suffix = "" if level == 0 else f"_L{level}"
    objs = []
    bones = skin_joints(glb)
    slots = slot_nodes(glb)
    for i, node in enumerate(glb.nodes()):
        if i in bones:
            continue
        label = (name if i == 0 else node["name"]) + suffix
        index = node["mesh"]
        if index is None:
            obj = bpy.data.objects.new(label, None)
        elif shared is not None and index in shared:
            obj = bpy.data.objects.new(label, shared[index])
        else:
            obj = _level_object(label, glb, index, scene=shared is not None, side=side,
                                geometry_only=geometry_only)
            if shared is not None:
                shared[index] = obj.data
        if i > 0:
            if node["parent"] is None and i in slots:  # a swap slot's skinned mesh (M1-51): in the asset's root
                obj.parent = objs[0]
                obj["greenware_slot"] = node["name"]
            elif node["parent"] not in bones:
                obj.parent = objs[node["parent"]]
            obj.matrix_parent_inverse = Matrix.Identity(4)
            obj.matrix_basis = _local_matrix(node)
            j = joints.get(node["name"])
            if j is not None:
                obj["greenware_node"] = node["name"]
                obj["greenware_joint"] = {"kind": j["kind"], "axis": list(j["axis"]), "limits": list(j["limits"])}
            a = (attachments or {}).get(node["name"])
            if a is not None:
                obj.empty_display_type = "ARROWS"
                obj.empty_display_size = 0.05
                obj["greenware_attachment"] = {"name": a["name"], "role": a["role"], "part": a["part"]}
        objs.append(obj)
    return objs


def _wind_channels(mesh, uvs, side):
    """A material can be shared by different plants. The anchor belongs to the mesh."""
    fields = side.get("values", {})
    if "kind" not in fields:
        return

    def read(name):
        field = fields[name]
        column = "xy".index(field["channel"])
        return (uv[column] for uv in uvs["TEXCOORD_" + str(field["set"])])

    table = side.get("wind_anchors")
    if table is not None and len(table) != len(side["parts"]):
        raise ValueError("Wind anchors differ from part count. Rebuild the bundle.")
    data = []
    for part, kind in zip(read("part"), read("kind")):
        if not 0 <= part < len(side["parts"]) or int(part) != part:
            raise ValueError("Invalid part for a wind anchor. Rebuild the bundle.")
        z = table[int(part)] if table is not None else (0. if kind > 0 else None)
        data.extend((0. if z is None else float(z), float(z is not None), 0.))
    channel = mesh.attributes.new("greenware_wind", "FLOAT_VECTOR", "POINT")
    channel.data.foreach_set("vector", data)


def _level_object(name: str, glb, mesh_index: int = 0, *, scene=False, side=None,
                  geometry_only=False) -> bpy.types.Object:
    verts, faces, mat_index, normals, uvs = [], [], [], [], {}
    materials = []
    colors = []
    prims = glb.primitives(mesh_index)
    painted = {p["material"] for p in prims if "COLOR_0" in p}
    has_color = bool(painted)
    for prim in prims:
        base = len(verts)
        verts += [_to_blender(p) for p in prim["POSITION"]]
        normals += [_to_blender(n) for n in prim["NORMAL"]]
        if has_color:
            rgba = prim.get("COLOR_0")
            colors.extend((tuple(c) if len(c) == 4 else (*c, 1.0) for c in rgba) if rgba is not None
                          else [(1., 1., 1., 1.)] * len(prim["POSITION"]))
        idx = prim["indices"]
        tris = [(base + idx[i], base + idx[i + 1], base + idx[i + 2]) for i in range(0, len(idx), 3)]
        faces += tris
        if prim["material"] not in materials:
            materials.append(prim["material"])
        mat_index += [materials.index(prim["material"])] * len(tris)
        for key, values in prim.items():
            if key.startswith("TEXCOORD_"):
                uvs.setdefault(key, [(0.0, 0.0)] * base)
                uvs[key] += values
        for key in uvs:
            if len(uvs[key]) < len(verts):
                uvs[key] += [(0.0, 0.0)] * (len(verts) - len(uvs[key]))
    mesh = bpy.data.meshes.new(name)
    mesh.from_pydata(verts, [], faces)
    mesh.update()
    gl_mats = {m["name"]: m for m in glb.json.get("materials", [])}
    for m in materials:
        look = gl_mats.get(m, {})
        # Geometry donors only need the indices. Never wire paint into a project shader while staging.
        mesh.materials.append(None if geometry_only else
                              _material(gltf_role(look, m), look, m in painted, glb=glb, scene=scene))
    mesh["greenware_roles"] = list(materials)  # slot IDs, independent of the material resource bound there
    if any(isinstance(look.get("extras"), dict) and "greenware_role" in look["extras"]
           for look in gl_mats.values()):
        mesh["greenware_group_slots"] = True
    mesh.polygons.foreach_set("material_index", mat_index)
    if has_color:
        attribute = mesh.color_attributes.new(name="COLOR_0", type="FLOAT_COLOR", domain="POINT")
        attribute.data.foreach_set("color", [value for rgba in colors for value in rgba])
        # Shared role materials also serve older meshes with no colour attribute.
        present = mesh.attributes.new("greenware_has_color", "FLOAT", "POINT")
        present.data.foreach_set("value", [1.0] * len(verts))
    if side:
        _wind_channels(mesh, uvs, side)
    for key in sorted(uvs, key=lambda k: int(k.split("_")[1])):
        layer = mesh.uv_layers.new(name=f"UV{key.split('_')[1]}")
        per_vertex = uvs[key]
        texture = key == "TEXCOORD_0"
        flat = []
        for loop in mesh.loops:
            u, v = per_vertex[loop.vertex_index]
            # UV0 is texture space: glTF's V runs down, Blender's up. The value sets (UV1 to UV4) hold
            # named values, kept exactly as written.
            flat += (u, 1.0 - v) if texture else (u, v)
        layer.data.foreach_set("uv", flat)
    mesh.normals_split_custom_set_from_vertices(normals)
    mesh.validate(clean_customdata=False)
    obj = bpy.data.objects.new(name, mesh)
    return obj


def set_damage(coll, state: str) -> None:
    """Change the selected piece for every level, leaving hidden levels hidden."""
    rows = [o for o in coll.objects if "greenware_damage" in o]
    if not any(o["greenware_damage"] == state for o in rows):
        raise ValueError(f"Unknown damage state {state}. Choose a name from gameplay.damage")
    for obj in rows:
        off = obj["greenware_damage"] != state
        obj.hide_render = off or obj.parent.hide_render
        obj.hide_viewport = off or obj.parent.hide_viewport
    coll["greenware_damage_state"] = state


def import_bundle(bundle_dir: str, *, geometry_only=False) -> bpy.types.Collection:
    """Use the same checks and rollback as File > Import, including on first placement."""
    from .transaction import import_bundle as checked_import

    return checked_import(bundle_dir, geometry_only=geometry_only)


def _import_staged(bundle_dir: str, *, geometry_only=False) -> bpy.types.Collection:
    """Open only the transaction's private copy of the verified sidecar and GLBs."""
    folder = Path(bundle_dir)
    (sidecar_path,) = folder.glob("*.gw.json")
    sidecar = json.loads(sidecar_path.read_text(encoding="utf-8"))
    refuse_failed(sidecar)
    check_values(sidecar)
    name = sidecar["asset"]
    glbs = [read_glb((folder / level["file"]).read_bytes()) for level in sidecar["levels"]]
    # Before anything is made: every role's material must be free for this request.
    for glb in glbs:
        for gl in glb.json.get("materials", []):
            problem = _role_conflict(gltf_role(gl, gl["name"]), bool(gl.get("doubleSided", False)))
            if problem:
                raise ValueError(problem)
    coll = bpy.data.collections.new(name)
    bpy.context.scene.collection.children.link(coll)
    coll["greenware_sidecar"] = json.dumps(sidecar)
    joints = {j["node"]: j for j in sidecar.get("joints", [])}
    # Blender has no level switch: each level keeps where it would show, at VIEW, as greenware_switch_m
    # (from, to; to is 0 for the last), and the far levels stay hidden.
    hand_over = switch_distances(sidecar)
    roots = []
    states = sidecar.get("gameplay", {}).get("damage", [])
    for i, glb in enumerate(glbs):
        points = {a["node"]: a for a in sidecar.get("attachments", [])} if i == 0 else {}  # level 0's only
        objs = _level_objects(name, glb, i, joints, points, side=sidecar, geometry_only=geometry_only)
        objs[0]["greenware_level"] = i
        if states:
            by_name = {n["name"]: o for n, o in zip(glb.nodes(), objs)}
            for state in states:
                piece = by_name.get(state["node"])
                if not piece or piece.type != "MESH" or piece.parent != objs[0]:
                    raise ValueError(f"Missing damage mesh {state['node']}. Rebuild this bundle")
                piece["greenware_damage"] = state["name"]
        roots.append(objs[0])
        if hand_over:
            objs[0]["greenware_switch_m"] = [hand_over[i - 1] if i else 0.0, hand_over[i] if i < len(hand_over) else 0.0]
        for obj in objs:
            coll.objects.link(obj)
            if i > 0:
                obj.hide_render = True
                obj.hide_viewport = True
        if i == 0 and sidecar.get("skeleton"):
            _rig(coll, objs[0], glb)
            arm, = (o for o in objs[0].children if o.type == "ARMATURE")
        elif sidecar.get("skeleton"):
            _bind_level(objs[0], glb, arm)
            follow = objs[0].constraints.new('COPY_TRANSFORMS')
            follow.target = roots[0]
    if states:
        set_damage(coll, states[0]["name"])
    _add_gameplay(coll, sidecar, roots[0])
    return coll


# glTF's frame into Blender's, as a turn: Blender (x, y, z) = glTF (x, -z, y).
_GL_TO_BLENDER = Matrix(((1, 0, 0), (0, 0, -1), (0, 1, 0)))


def _on_bone(obj, arm, name, rest_local):
    """Bone parenting starts at the tail. Our local transform starts at the head."""
    bone = arm.data.bones[name]
    obj.parent = arm
    obj.parent_type = "BONE"
    obj.parent_bone = name
    obj.matrix_basis = Matrix.Translation((0, -bone.length, 0)) @ rest_local


def _bind_level(obj, glb, arm):
    nodes, slots = glb.nodes(), slot_nodes(glb)
    joints = glb.json["skins"][0]["joints"]
    if set(arm.data.bones.keys()) != {nodes[i]["name"] for i in joints}:
        raise ValueError("The character level needs the same bones as the original. Rebuild the asset.")
    # The root's own mesh, if it has one, then each swap slot's object (M1-51): each weighted to the one armature.
    skinned = [(obj, nodes[0]["mesh"])] if nodes[0]["mesh"] is not None else []
    by_slot = {o["greenware_slot"]: o for o in obj.children if "greenware_slot" in o}
    skinned += [(by_slot[nodes[i]["name"]], nodes[i]["mesh"]) for i in sorted(slots)]
    for target, mesh_index in skinned:
        # Each placement has a separate armature modifier even when Blender has
        # already created vertex groups for this shared mesh.
        mod = target.modifiers.new("Armature", "ARMATURE")
        mod.object = arm
        if target.vertex_groups:
            continue
        groups = [target.vertex_groups.new(name=nodes[j]["name"]) for j in joints]
        base = 0
        for prim in glb.primitives(mesh_index):
            for v, (js, ws) in enumerate(zip(prim["JOINTS_0"], prim["WEIGHTS_0"])):
                for k, w in zip(js, ws):
                    if w > 0:
                        groups[k].add([base + v], w, "REPLACE")
            base += len(prim["POSITION"])


def _rig(coll, obj, glb) -> None:
    """A skinned level (M0-20). The root object keeps the mesh, weighted by one vertex group a bone and deformed
    by an Armature modifier. The armature, <asset>_rig, is the root's child: each bone at its rest frame in Blender's
    frame, its own Y along it as in glTF, as long as the bone (a point bone is drawn 2 cm long). Each authored take has an editable Action. For one asset,
    the test clip is
    the armature's active action, <asset>_<clip>, LINEAR, its 0 s at the scene's start frame and its keys at the
    scene's frame rate (as greenware_clip records), so at the start frame the asset is at rest and Play bends it.
    (A muted NLA track was tried first: unmuting it from Python does not reach a graph already built.)"""
    nodes = glb.nodes()
    skin = glb.json["skins"][0]
    joints = skin["joints"]
    lengths = {}
    side = json.loads(coll["greenware_sidecar"])
    sockets = {s["node"] for s in side.get("attachments", [])}
    slots = slot_nodes(glb)
    if any(i and i not in joints and i not in slots and (n["name"] not in sockets or n["parent"] not in joints)
           for i, n in enumerate(nodes)):
        raise ValueError("unexpected non-bone node in the character skeleton")
    for b in side["skeleton"]["bones"]:
        lengths[b["name"]] = float(b["length"])
    data = bpy.data.armatures.new(f"{obj.name}_rig")
    arm = bpy.data.objects.new(f"{obj.name}_rig", data)
    coll.objects.link(arm)
    arm.parent = obj
    arm.matrix_parent_inverse = Matrix.Identity(4)
    arm["greenware_rig"] = 0
    rest = {}
    for j in joints:
        n = nodes[j]
        local = _local_matrix(n)
        rest[j] = rest[n["parent"]] @ local if n["parent"] in rest else local
    layer = bpy.context.view_layer
    before = layer.objects.active
    layer.objects.active = arm
    bpy.ops.object.mode_set(mode="EDIT")
    try:
        for j in joints:
            n = nodes[j]
            eb = data.edit_bones.new(n["name"])
            eb.head, eb.tail = (0.0, 0.0, 0.0), (0.0, max(lengths.get(n["name"], 0.0), 0.02), 0.0)
            eb.matrix = rest[j]
            if n["parent"] in rest:
                eb.parent = data.edit_bones[nodes[n["parent"]]["name"]]
    finally:
        bpy.ops.object.mode_set(mode="OBJECT")
        layer.objects.active = before
    markers = {"socket_" + o["greenware_attachment"]["name"]: o for o in coll.objects if "greenware_attachment" in o}
    for n in nodes:
        if n["name"] in sockets:
            _on_bone(markers[n["name"]], arm, nodes[n["parent"]]["name"], _local_matrix(n))
    _bind_level(obj, glb, arm)
    from .performance import install
    install(coll, arm, obj.name, glb, nodes, joints, _GL_TO_BLENDER.to_quaternion(), side["skeleton"])


def _turn(axes) -> Matrix:
    """A turn whose own X and Y lie along the first two axes (made square to each other)."""
    x = Vector(axes[0]).normalized()
    y = (Vector(axes[1]) - Vector(axes[1]).dot(x) * x).normalized()
    return Matrix((x, y, x.cross(y))).transposed()


def _add_gameplay(coll, sidecar: dict, root) -> None:
    """The collision shapes as objects in their own <asset>_collision collection, each a child of level 0's root
    so that it moves with the asset, and the surfaces, mass and project data as the collection's properties."""
    g = sidecar.get("gameplay", {})
    surface = g.get("surface", {})
    shapes = g.get("collision", [])
    if shapes:
        holder = bpy.data.collections.new(f"{sidecar['asset']}_collision")
        coll.children.link(holder)
        bpy.context.view_layer.update()
        joints = {obj.get("greenware_node", obj.name): obj for obj in root.children_recursive
                  if "greenware_joint" in obj}
        for s in shapes:
            name = f"{sidecar['asset']}_collision_{s['group']}"
            data = {"group": s["group"], "shape": s["shape"]}
            if "name" in s:
                data["name"] = s["name"]
            if s["shape"] == "capsule":
                obj = bpy.data.objects.new(name, None)
                obj.empty_display_type = "SINGLE_ARROW"
                obj.empty_display_size = s["length"] / 2 + s["radius"]
                along = Vector(s["axis"]).to_track_quat("Z", "Y").to_matrix().to_4x4()  # the empty's own Z
                place = Matrix.Translation(s["center"]) @ along
                data |= {"radius": s["radius"], "length": s["length"]}
            else:
                mesh = bpy.data.meshes.new(name)
                bm = bmesh.new()
                if s["shape"] == "box":
                    half = [v / 2 for v in s["size"]]
                    for x in (-1, 1):
                        for y in (-1, 1):
                            for z in (-1, 1):
                                bm.verts.new((x * half[0], y * half[1], z * half[2]))
                    data["size"] = list(s["size"])
                else:
                    for p in s["points"]:
                        bm.verts.new(p)
                bmesh.ops.convex_hull(bm, input=list(bm.verts))
                bm.to_mesh(mesh)
                bm.free()
                obj = bpy.data.objects.new(name, mesh)
                obj.display_type = "WIRE"
                place = Matrix.Identity(4)  # a hull's corners are already in the asset frame
                if s["shape"] == "box":
                    place = Matrix.Translation(s["center"]) @ _turn(s["axes"]).to_4x4()
            if "bone" in s:
                arm = next(o for o in root.children if o.type == "ARMATURE")
                bone = arm.data.bones[s["bone"]]
                _on_bone(obj, arm, bone.name, bone.matrix_local.inverted() @ place)
            else:
                obj.parent = joints[s["node"]] if "node" in s else root
                obj.matrix_basis = obj.parent.matrix_world.inverted() @ place
            obj.hide_render = True
            obj["greenware_collision"] = json.dumps(data)
            if s["group"] in surface:
                obj["greenware_surface"] = surface[s["group"]]
            holder.objects.link(obj)
    if surface:
        coll["greenware_surface"] = json.dumps(surface, sort_keys=True)
    if "mass_kg" in g:
        coll["greenware_mass_kg"] = float(g["mass_kg"])
    if g.get("project"):
        coll["greenware_project"] = json.dumps(g["project"], sort_keys=True)
