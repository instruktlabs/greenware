"""Run inside Blender: import a bundle with greenware-blender, read it back into a receipt, draw a picture.

    blender -b --factory-startup --python-exit-code 1 --python receipt.py -- <bundle> <out folder>
"""
import base64
import json
import math
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE)]  # the package as a user installs it: it carries its own helpers

import bpy  # noqa: E402
from mathutils import Matrix, Vector  # noqa: E402

from greenware_blender.importer import IMPORTER, set_damage  # noqa: E402
# Through the transaction, as File > Import does: the bundle's files are checked, and a failure leaves nothing.
from greenware_blender.transaction import import_bundle  # noqa: E402
from greenware_blender.greenware_switch import VIEW  # noqa: E402


def _bounds(objs):
    """From the vertices in their world places: a turned object's own box would overshoot."""
    pts = [o.matrix_world @ v.co for o in objs for v in o.data.vertices]
    return ([min(p[i] for p in pts) for i in range(3)], [max(p[i] for p in pts) for i in range(3)])


def _picture(objs, path: Path) -> str:
    scene = bpy.context.scene
    lo, hi = _bounds(objs)
    centre = Vector([(a + b) / 2 for a, b in zip(lo, hi)])
    radius = max(0.05, (Vector(hi) - Vector(lo)).length / 2)
    cam_data = bpy.data.cameras.new("gw_camera")
    cam_data.lens = 50
    cam = bpy.data.objects.new("gw_camera", cam_data)
    scene.collection.objects.link(cam)
    # front-right and above: the front is -Y, the right is -X
    direction = Vector((-0.55, -1.0, 0.6)).normalized()
    cam.location = centre + direction * radius * 3.2
    cam.rotation_euler = (centre - cam.location).to_track_quat("-Z", "Y").to_euler()
    scene.camera = cam
    sun_data = bpy.data.lights.new("gw_sun", "SUN")
    sun_data.energy = 3.0
    sun = bpy.data.objects.new("gw_sun", sun_data)
    sun.rotation_euler = (math.radians(50), 0, math.radians(-35))
    scene.collection.objects.link(sun)
    world = bpy.data.worlds.new("gw_world")
    world.color = (0.35, 0.38, 0.42)
    world.use_nodes = True
    background = world.node_tree.nodes.get("Background")
    if background is not None:
        background.inputs["Color"].default_value = (0.1, 0.115, 0.14, 1.0)  # linear for sRGB (0.35, 0.38, 0.42)
        background.inputs["Strength"].default_value = 1.0
    scene.world = world
    scene.render.resolution_x = scene.render.resolution_y = 512
    scene.render.image_settings.file_format = "PNG"
    scene.render.filepath = str(path)
    used = None
    for engine in ("BLENDER_EEVEE", "BLENDER_EEVEE_NEXT", "BLENDER_WORKBENCH"):
        try:
            scene.render.engine = engine
            bpy.ops.render.render(write_still=True)
            used = engine
            break
        except Exception:
            continue
    return used or "none"


def _look_at(eye, target, up) -> Matrix:
    """A camera or light's world matrix at `eye`, its -Z toward `target` and its +Y along `up`."""
    z = (Vector(eye) - Vector(target)).normalized()
    x = Vector(up).cross(z).normalized()
    y = z.cross(x)
    m = Matrix((x, y, z)).transposed().to_4x4()
    m.translation = Vector(eye)
    return m


def _sheet_views(roots, out_dir: Path) -> dict:
    """The review sheet's side views, drawn with the sheet's camera and sun as Greenware gives them in Blender's
    frame (sheet-views.json, M2-08): orthographic, level 0 alone, on a clear background (alpha kept)."""
    ask = out_dir / "sheet-views.json"
    if not ask.is_file():
        return {}
    spec = json.loads(ask.read_text(encoding="utf-8"))
    scene = bpy.context.scene
    hidden = [o for root in roots[1:] for o in _tree(root) if not o.hide_render]
    for o in hidden:  # level 0 alone, as the sheet's side views draw it
        o.hide_render = True
    sun = bpy.data.objects.get("gw_sun")
    if sun is not None:  # one sun, toward look-1's: a sun light shines along its own -Z
        sun.matrix_world = _look_at([0.0, 0.0, 0.0], [-c for c in spec["sun"]],
                                    [0.0, 0.0, 1.0] if abs(spec["sun"][2]) < 0.99 else [0.0, 1.0, 0.0])
    restore = _sheet_light(scene, sun, spec.get("light"))
    cam_data = bpy.data.cameras.new("gw_sheet_camera")
    cam_data.type = "ORTHO"
    cam = bpy.data.objects.new("gw_sheet_camera", cam_data)
    scene.collection.objects.link(cam)
    scene.camera = cam
    scene.render.film_transparent = True
    scene.render.image_settings.color_mode = "RGBA"
    scene.render.resolution_x = scene.render.resolution_y = int(spec["size"])
    out = {}
    try:
        for v in spec["views"]:
            cam_data.ortho_scale = float(v["height"])
            cam_data.clip_start = max(1e-4, float(v["far"]) * 1e-5)
            cam_data.clip_end = float(v["far"])
            cam.matrix_world = _look_at(v["eye"], v["target"], v["up"])
            name = spec["file"].format(v["name"])
            scene.render.filepath = str(out_dir / name)
            bpy.ops.render.render(write_still=True)
            out[v["name"]] = name
        _far_pictures(spec, roots, cam, cam_data, scene, out_dir)
    finally:
        for o in hidden:
            o.hide_render = False
        restore()
    return out


_FAR_PICTURES: dict = {}  # each far level's picture, drawn with the sheet's front camera, level alone (M1-13)


def _far_pictures(spec, roots, cam, cam_data, scene, out_dir: Path) -> None:
    """Each far level sheet-views.json asks for, alone, through one of the sheet's cameras, beside level 0's views."""
    far = spec.get("far")
    if not far:
        return
    v = next(v for v in spec["views"] if v["name"] == far["view"])
    cam_data.ortho_scale = float(v["height"])
    cam_data.clip_start = max(1e-4, float(v["far"]) * 1e-5)
    cam_data.clip_end = float(v["far"])
    cam.matrix_world = _look_at(v["eye"], v["target"], v["up"])
    near = [o for o in _tree(roots[0]) if not o.hide_render]
    selected = {o.get("greenware_damage") for o in near}
    for o in near:
        o.hide_render = True
    try:
        for k in far["levels"]:
            shown = [o for o in _tree(roots[k]) if o.get("greenware_damage") in selected]
            for o in shown:
                o.hide_render = False
            name = far["file"].format(k)
            scene.render.filepath = str(out_dir / name)
            bpy.ops.render.render(write_still=True)
            _FAR_PICTURES[str(k)] = name
            for o in shown:
                o.hide_render = True
    finally:
        for o in near:
            o.hide_render = False


def _sheet_light(scene, sun, light):
    """look-1's light for the sheet's views, as sheet-views.json gives it; returns what puts the stage back, so the
    receipt's own picture and anything else keep theirs. The sun's strength is Blender's own unit for it (a matte
    surface facing it returns albedo * strength / pi). Use the reference panorama when available,
    falling back to the horizon colour for older sheets. The view transform is the sheet's tone curve,
    Khronos PBR Neutral, where this Blender has it, else Standard."""
    if not light:
        return lambda: None
    settings, world = scene.view_settings, scene.world
    background = world.node_tree.nodes.get("Background") if world is not None and world.use_nodes else None
    kept = {"view": (settings.view_transform, settings.look, settings.exposure, settings.gamma)}
    if sun is not None:
        kept["sun"] = (sun.data.energy, tuple(sun.data.color))
        sun.data.energy = float(light["sun_strength"])
        sun.data.color = light["sun_colour"]
    if background is not None:
        kept["world"] = (tuple(background.inputs["Color"].default_value), background.inputs["Strength"].default_value)
        background.inputs["Color"].default_value = (*light["sky"]["horizon"], 1.0)
        background.inputs["Strength"].default_value = 1.0
        if "environment" in light:
            sky = light["environment"]
            width, height = sky["width"], sky["height"]
            pixels = base64.b64decode(sky["linear_rgba"], validate=True)
            image = bpy.data.images.new("gw_sky", width, height, alpha=True, float_buffer=True, is_data=True)
            # Blender's pixel rows start at the bottom. Keep the scene-linear values.
            stride = width * 4
            image.pixels.foreach_set([v / 255 for y in reversed(range(height))
                                      for v in pixels[y * stride:(y + 1) * stride]])
            image.update()
            env = world.node_tree.nodes.new("ShaderNodeTexEnvironment")
            env.image = image
            world.node_tree.links.new(env.outputs["Color"], background.inputs["Color"])
            background.inputs["Strength"].default_value = sky["diffuse"]
            kept["map"] = env, image
            _SHEET_LIGHT["sky"] = "look-1 sky for ambient light and reflections"
    try:
        settings.view_transform = "Khronos PBR Neutral"
    except TypeError:
        settings.view_transform = "Standard"
    settings.look, settings.exposure, settings.gamma = "None", 0.0, 1.0

    def restore():
        settings.view_transform, settings.look, settings.exposure, settings.gamma = kept["view"]
        if "sun" in kept:
            sun.data.energy, sun.data.color = kept["sun"]
        if "map" in kept:
            env, image = kept["map"]
            world.node_tree.nodes.remove(env)
            bpy.data.images.remove(image)
        if "world" in kept:
            background.inputs["Color"].default_value, background.inputs["Strength"].default_value = kept["world"]

    _SHEET_LIGHT["view_transform"] = settings.view_transform
    return restore


_SHEET_LIGHT: dict = {}  # how this Blender lit the sheet's views, for the receipt


def _roles(mesh) -> list:
    """Each slot's role as the importer recorded it (Blender names a two-sided role's material <role>_TwoSided)."""
    if "greenware_roles" in mesh:
        return [str(r) for r in mesh["greenware_roles"]]
    return [m.name if m else "" for m in mesh.materials]


def _corners(obj) -> dict:
    """A level's triangles as Blender holds them, corner by corner: position, split normal, each UV set; and the
    material each triangle is drawn with, from its own slot."""
    mesh = obj.data
    mesh.calc_loop_triangles()
    mw = obj.matrix_world
    rot = mw.to_3x3()
    attribute = mesh.color_attributes.get("COLOR_0")
    color = []
    normals = mesh.corner_normals
    slots = _roles(mesh)
    pos, nrm, material = [], [], []
    uv = {int(layer.name[2:]): [] for layer in mesh.uv_layers}
    layers = {int(layer.name[2:]): layer.data for layer in mesh.uv_layers}
    for tri in mesh.loop_triangles:
        material.append(slots[tri.material_index] if tri.material_index < len(slots) else "")
        for loop in tri.loops:
            v = mesh.loops[loop].vertex_index
            pos.append(list(mw @ mesh.vertices[v].co))
            nrm.append(list((rot @ normals[loop].vector).normalized()))
            if attribute is not None:
                color.append(list(attribute.data[v if attribute.domain == "POINT" else loop].color))
            for s, data in layers.items():
                uv[s].append(list(data[loop].uv))
    # Blender's UV0 runs V up; the value sets are kept as written.
    return {"level": 0, "position": pos, "normal": nrm, "uv": {str(k): v for k, v in uv.items()}, "uv0_v_up": True,
            "material": material, **({"color": color} if attribute is not None else {})}


class _Unread(Exception):
    """The node graph feeding an input is not one the receipt can follow."""


def _from(sock):
    """The link into an input, or None."""
    return sock.links[0] if sock.is_linked and sock.links else None


def _colour_path(sock):
    """What feeds a colour input: (the factor's red, green and blue, the image or None). It walks through the
    importer's MULTIPLY mixes (a tint, or vertex paint) to an image node."""
    link = _from(sock)
    if link is None:
        return [float(c) for c in sock.default_value[:3]], None
    node = link.from_node
    if node.type == "TEX_IMAGE" and link.from_socket.name == "Color":
        return [1.0, 1.0, 1.0], node.image
    if node.type == "MIX_RGB" and node.blend_type == "MULTIPLY":
        factor, image = [1.0, 1.0, 1.0], None
        for side in (node.inputs[1], node.inputs[2]):
            feed = _from(side)
            if feed is not None and feed.from_node.type == "VERTEX_COLOR":
                continue  # vertex paint, not part of the material's own colour
            f, im = _colour_path(side)
            factor = [a * b for a, b in zip(factor, f)]
            image = image or im
        return factor, image
    raise _Unread(f"{sock.name} is fed by a {node.type} node the receipt does not follow")


def _scalar_path(sock):
    """What feeds a number input: (its factor, (image, channel) or None). A MULTIPLY gives the factor; a Separate
    Color node names the picture's channel."""
    link = _from(sock)
    if link is None:
        return float(sock.default_value), None
    node = link.from_node
    if node.type == "MATH" and node.operation == "MULTIPLY":
        a, b = node.inputs[0], node.inputs[1]
        if a.is_linked and b.is_linked:
            raise _Unread(f"{sock.name} is a product of two links")
        fed, fixed = (a, b) if a.is_linked else (b, a)
        f, source = _scalar_path(fed)
        return float(fixed.default_value) * f, source
    if node.type == "SEPARATE_COLOR":
        _, image = _colour_path(node.inputs["Color"])
        if image is None:
            raise _Unread(f"{sock.name} separates a colour with no picture")
        return 1.0, (image, link.from_socket.name)
    if node.type == "TEX_IMAGE" and link.from_socket.name == "Alpha":
        return 1.0, (node.image, "Alpha")
    raise _Unread(f"{sock.name} is fed by a {node.type} node the receipt does not follow")


_DETAIL_FIELDS = ("normal_map", "normal_scale", "occlusion_map", "occlusion_strength")


def _linear_picture(sock):
    """Follow the actual input through the texture and its UV selector."""
    link = _from(sock)
    if not link or link.from_node.type != "TEX_IMAGE" or link.from_socket.name != "Color":
        raise _Unread("expected a direct image colour link")
    node = link.from_node
    if node.mute or not node.image or node.image.colorspace_settings.name != "Non-Color":
        raise _Unread("the texture is muted, missing or not linear data")
    source = _from(node.inputs["Vector"])
    if not source or source.from_node.type != "UVMAP" or source.from_node.uv_map != "UV0" or source.from_node.mute:
        raise _Unread("cannot verify the UV0 source")
    return [int(n) for n in node.image.size]


def _normal_settings(node):
    """Only report scale when the entire tangent-space transform still holds."""
    def source(sock, kind):
        link = _from(sock)
        if not link or link.from_node.type != kind or link.from_node.mute:
            raise _Unread(f"missing {kind} on the active tangent path")
        return link.from_node

    def constant(sock, expected):
        if sock.is_linked or tuple(sock.default_value) != expected:
            raise _Unread("the tangent-space conversion has been edited")

    if (node.type != "NORMAL_MAP" or node.mute or node.space != "TANGENT" or node.uv_map != "UV0"
            or node.inputs["Strength"].is_linked or node.inputs["Strength"].default_value != 1.0):
        raise _Unread("a UV0 tangent Normal Map at unit Strength is required to read Normal Scale")
    encode = source(node.inputs["Color"], "VECT_MATH")
    decode = source(encode.inputs[0], "VECT_MATH")
    scale = source(encode.inputs[1], "COMBXYZ")
    if encode.operation != "MULTIPLY_ADD" or decode.operation != "MULTIPLY_ADD":
        raise _Unread("the two tangent-space operations have been edited")
    constant(encode.inputs[2], (.5, .5, .5))
    constant(decode.inputs[1], (1., 1., 1.))
    constant(decode.inputs[2], (-.5, -.5, -.5))
    amount = source(scale.inputs["X"], "VALUE")
    if (amount != source(scale.inputs["Y"], "VALUE") or scale.inputs["Z"].is_linked
            or scale.inputs["Z"].default_value != 1.0):
        raise _Unread("the lateral components must share a single Normal Scale")
    return _linear_picture(decode.inputs[0]), float(amount.outputs[0].default_value)


def _surface_settings(tree, bsdf, out):
    normal = _from(bsdf.inputs["Normal"])
    if normal:
        try:
            size, amount = _normal_settings(normal.from_node)
            out.update(normal_map=True, normal_map_size=size, normal_scale=amount)
        except _Unread as e:
            out["not_read"].update(normal_map=str(e), normal_scale=str(e))

    groups = [node for node in tree.nodes if node.type == "GROUP" and node.node_tree
              and node.node_tree.name.split(".")[0] == "glTF Material Output" and "Occlusion" in node.inputs]
    if not groups:
        return
    try:
        if len(groups) != 1 or groups[0].mute:
            raise _Unread("the glTF occlusion group is muted or ambiguous")
        source = _from(groups[0].inputs["Occlusion"])
        amount = 1.
        if source and source.from_node.type == "MIX":
            mix = source.from_node
            if (mix.mute or mix.data_type != "RGBA" or mix.blend_type != "MIX" or mix.inputs["Factor"].is_linked
                    or mix.inputs[6].is_linked or tuple(mix.inputs[6].default_value[:3]) != (1., 1., 1.)):
                raise _Unread("the occlusion mix needs a white input and numeric strength")
            amount = float(mix.inputs["Factor"].default_value)
            source = _from(mix.inputs[7])
        if (not source or source.from_node.type != "SEPARATE_COLOR" or source.from_node.mode != "RGB"
                or source.from_node.mute or source.from_socket.name != "Red"):
            raise _Unread("the glTF Occlusion socket does not trace to the red channel")
        size = _linear_picture(source.from_node.inputs["Color"])
        out.update(occlusion_map=True, occlusion_map_size=size, occlusion_strength=amount,
                   occlusion_usage="Stored on glTF Material Output. Principled has no occlusion input.")
    except _Unread as e:
        out["not_read"].update(occlusion_map=str(e), occlusion_strength=str(e))


def _material_settings(mat) -> dict:
    """A material's settings as its Principled BSDF holds them, read from the node graph Blender renders (the
    material's own metallic and roughness are viewport values only)."""
    out: dict = {"not_read": {}}
    fields = ("metallic", "roughness", "alpha_mode", "alpha_cutoff", "base_map", "mr_map", "base_color")
    tree = mat.node_tree if mat.use_nodes else None
    outputs = [n for n in (tree.nodes if tree else []) if n.type == "OUTPUT_MATERIAL" and n.is_active_output]
    surface = _from(outputs[0].inputs["Surface"]) if outputs else None
    if surface is None or surface.from_node.type != "BSDF_PRINCIPLED":
        out["not_read"] = {f: "the surface is not a Principled BSDF" for f in fields + _DETAIL_FIELDS}
        return out
    bsdf = surface.from_node
    _surface_settings(tree, bsdf, out)
    if not bsdf.inputs["Emission Color"].is_linked and not bsdf.inputs["Emission Strength"].is_linked:
        out["glow"] = list(bsdf.inputs["Emission Color"].default_value[:3])
        out["glow_strength"] = float(bsdf.inputs["Emission Strength"].default_value)
    colour = alpha_factor = None
    try:  # Base Color: the factor (a tint's colour, or the input's own) and the picture it samples
        colour, image = _colour_path(bsdf.inputs["Base Color"])
        out["base_map"] = image is not None
        if image is not None:
            out["base_map_size"] = [int(image.size[0]), int(image.size[1])]
    except _Unread as e:
        out["not_read"].update(base_map=str(e), base_color=str(e))
    mr = {}
    for field, name in (("metallic", "Metallic"), ("roughness", "Roughness")):
        try:  # the Principled input, followed through its MULTIPLY and Separate Color nodes
            out[field], mr[field] = _scalar_path(bsdf.inputs[name])
        except _Unread as e:
            out["not_read"][field] = str(e)
    if "metallic" in mr and "roughness" in mr:
        m, r = mr["metallic"], mr["roughness"]
        # glTF keeps roughness in the picture's green and metal in its blue: bound only if both come from there.
        out["mr_map"] = bool(m and r and m[0] == r[0] and m[1] == "Blue" and r[1] == "Green")
        if out["mr_map"]:
            out["mr_map_size"] = [int(m[0].size[0]), int(m[0].size[1])]
    else:
        out["not_read"]["mr_map"] = "metallic or roughness could not be followed"
    alpha = bsdf.inputs["Alpha"]
    link = _from(alpha)
    try:  # Blender has no alpha mode: a GREATER_THAN into Alpha is a cut-out; any other alpha below 1 blends
        if link is not None and link.from_node.type == "MATH" and link.from_node.operation == "GREATER_THAN":
            cmp = link.from_node
            if cmp.inputs[1].is_linked:
                raise _Unread("the cut-off is linked")
            out["alpha_mode"], out["alpha_cutoff"] = "MASK", float(cmp.inputs[1].default_value)
            alpha_factor, _ = _scalar_path(cmp.inputs[0])
        elif link is None:
            alpha_factor = float(alpha.default_value)
            out["alpha_mode"] = "OPAQUE" if alpha_factor >= 1.0 - 1e-6 else "BLEND"
        else:
            alpha_factor, _ = _scalar_path(alpha)
            out["alpha_mode"] = "BLEND"
    except _Unread as e:
        out["not_read"].update(alpha_mode=str(e), alpha_cutoff=str(e))
    if colour is not None:
        out["base_color"] = colour + ([alpha_factor] if alpha_factor is not None else [])
    if not out["not_read"]:
        del out["not_read"]
    return out


def _materials(roots) -> dict:
    """Each role's material settings, read from Blender's own material, over every level."""
    out = {}
    for root in roots:
        for o in _meshes(_tree(root)):
            for role, m in zip(_roles(o.data), o.data.materials):
                if m is not None and role not in out:
                    out[role] = _material_settings(m)
    return out


def _bound(roots) -> dict:
    """The material each slot draws with, over every level, by its name (a linked one's with its file) and Blender's own
    id for it in this session; and whether the project made it or Greenware did (M1-12)."""
    out = {}
    for root in roots:
        for o in _meshes(_tree(root)):
            for slot, placed in zip(_roles(o.data), o.material_slots):
                m = placed.material
                made = "none" if m is None else "greenware" if "greenware_role" in m else "project"
                entry = {"id": f"{m.name_full} #{m.session_uid}" if m else None, "from": made}
                if entry not in out.setdefault(slot, []):
                    out[slot].append(entry)
    return out


def _tree(root) -> list:
    """A level's root object and every object under it: its moving parts' nodes (not its collision shapes)."""
    return [root, *sorted((o for o in root.children_recursive if "greenware_collision" not in o), key=lambda o: o.name)]


def _meshes(objs) -> list:
    return [o for o in objs if o.type == "MESH"]


def _corners_of(objs) -> dict:
    """A level's corners over several objects, each in its world place."""
    parts = [_corners(o) for o in _meshes(objs)]
    sets = set.intersection(*(set(p["uv"]) for p in parts)) if parts else set()
    colors = {}
    if any("color" in p for p in parts):
        colors["color"] = [c for p in parts for c in (p["color"] if "color" in p else [[1., 1., 1., 1.]] * len(p["position"]))]
    return {**colors, "level": 0, "position": [c for p in parts for c in p["position"]],
            "normal": [c for p in parts for c in p["normal"]],
            "uv": {s: [c for p in parts for c in p["uv"][s]] for s in sorted(sets)}, "uv0_v_up": True,
            "material": [m for p in parts for m in p["material"]]}


def _motion(joint: dict, at: float) -> Matrix:
    """The importer's stored joint, moved `at` (metres or degrees) in the object's own frame."""
    axis = Vector(joint["axis"])
    if joint["kind"] == "slide":
        return Matrix.Translation(axis * at)
    return Matrix.Rotation(math.radians(at), 4, axis)


def _sockets(objs) -> list:
    """Each attachment point's empty: the object it rides in, its place and its own axes, in the world."""
    out = []
    for o in sorted(objs, key=lambda o: o.name):
        if "greenware_attachment" in o:
            m = o.matrix_world.to_3x3().normalized()
            out.append({"name": o.name, "type": o.type, "parent": o.parent_bone or o.parent.name, "position": list(o.matrix_world.translation),
                        "axes": [list(m.col[i]) for i in range(3)]})
    return out


def _joints(objs, coll) -> list:
    """Each moving part's object: its parent, pivot and stored limits, and its corners and those of the objects
    on it, moved by Blender to each limit."""
    out = []
    for o in objs:
        if "greenware_joint" not in o:
            continue
        joint = o["greenware_joint"].to_dict()
        rest = o.matrix_basis.copy()
        moved = []
        for at in joint["limits"]:
            o.matrix_basis = rest @ _motion(joint, at)
            bpy.context.view_layer.update()
            moved.append({"at": at, "corners": _corners_of(_tree(o)), "sockets": _sockets(objs),
                          "collision": [shape for shape in _collision(coll) if "node" in shape]})
        o.matrix_basis = rest
        bpy.context.view_layer.update()
        out.append({"node": o.name, "parent": o.parent.name, "kind": joint["kind"], "limits": list(joint["limits"]),
                    "pivot": list(o.matrix_world.translation), "moved": moved})
    return out


def _collision(coll) -> list:
    """Each collision object in the asset's <asset>_collision collection, in the world: a box mesh's corners, a
    capsule empty's two sphere centres (its own Z) and radius, a hull mesh's corners."""
    out = []
    for child in coll.children:
        for o in child.objects:
            if "greenware_collision" not in o:
                continue
            d = json.loads(o["greenware_collision"])
            e = {"group": d["group"], "shape": d["shape"], "type": o.type, "surface": o.get("greenware_surface", "")}
            e["name"] = d.get("name", d["group"])
            if o.parent_bone:
                e["bone"] = o.parent_bone
            if o.parent is not None and "greenware_joint" in o.parent:
                e["node"] = o.parent.get("greenware_node", o.parent.name)
            m = o.matrix_world
            if d["shape"] == "capsule":
                e["ends"] = [list(m @ Vector((0, 0, s * d["length"] / 2))) for s in (-1, 1)]
                e["radius"] = d["radius"] * m.to_scale()[0]
                box = [Vector(p) + Vector((s, s, s)) * e["radius"] for p in e["ends"] for s in (-1, 1)]
            else:
                e["corners" if d["shape"] == "box" else "points"] = [list(m @ v.co) for v in o.data.vertices]
                box = [m @ Vector(c) for c in o.bound_box]  # Blender's own box of the mesh, taken to the world
            e["bounds"] = {"min": [min(p[i] for p in box) for i in range(3)],
                           "max": [max(p[i] for p in box) for i in range(3)]}
            out.append(e)
    return out


def _names(coll, roots) -> dict:
    """The names Blender holds after the import, from its own objects and materials (M2-08): the asset's node and
    each moving part's, each with its parent object; the material in each slot, over every level (a slot has no name
    of its own in Blender); each attachment point's empty and each collision object, with the object or bone it is
    parented to. A collision object parented to nothing rides on the asset, its collection's owner."""
    level0 = _tree(roots[0])
    nodes = [{"name": roots[0].name, "parent": None}]
    nodes += [{"name": o.name, "parent": o.parent.name if o.parent else None}
              for o in level0 if "greenware_joint" in o]
    slots = []
    for root in roots:
        for o in _meshes(_tree(root)):
            for m in o.data.materials:
                if m is not None and m.name not in slots:
                    slots.append(m.name)
    attachments = [{"name": o.name, "parent": o.parent_bone or (o.parent.name if o.parent else None)}
                   for o in level0 if "greenware_attachment" in o]
    colliders = []
    for child in coll.children:
        for o in child.objects:
            if "greenware_collision" in o:
                parent = o.parent_bone or (o.parent.name if o.parent is not None else coll.name)
                colliders.append({"name": o.name, "parent": parent})
    return {"nodes": nodes, "slots": slots, "attachments": attachments, "colliders": colliders}


def _damage(coll, root):
    states = json.loads(coll["greenware_sidecar"]).get("gameplay", {}).get("damage", [])
    if not states:
        return []

    def observe():
        bpy.context.view_layer.update()
        rows = [o for o in root.children if "greenware_damage" in o]
        if any(o.visible_get() == o.hide_render for o in rows):
            raise ValueError("damage differs between viewport and render")
        return [o["greenware_damage"] for o in rows if o.visible_get()]

    history = [observe()]
    for state in [*states, states[0]]:
        set_damage(coll, state["name"])
        history.append(observe())
    return history


def _gameplay(coll) -> dict:
    """The gameplay data Blender keeps, all as data: the collision objects and the collection's properties."""
    out = {"kept": {}}
    if any("greenware_collision" in o for c in coll.children for o in c.objects):
        out["kept"]["collision"] = "data"
    if "greenware_surface" in coll:
        out["surface"] = json.loads(coll["greenware_surface"])
        out["kept"]["surface"] = "data"
    if "greenware_mass_kg" in coll:
        out["mass_kg"] = float(coll["greenware_mass_kg"])
        out["kept"]["mass_kg"] = "data"
    if "greenware_project" in coll:
        out["project"] = json.loads(coll["greenware_project"])
        out["kept"]["project"] = "data"
    return out


def _skinned(root) -> list:
    """The level's skinned objects: the root's own mesh, if it has one, then each swap slot's (M1-51), by name."""
    own = [root] if root.type == "MESH" else []
    return own + sorted((o for o in root.children if "greenware_slot" in o), key=lambda o: o["greenware_slot"])


def _slots(root) -> list:
    """Each swap slot as Blender holds it (M1-51): its object and mesh, the armature that deforms it, its bones
    in its vertex groups' order, its triangles and its roles; and whether hiding it hides it, and showing it again
    shows it, in the view and the render, leaving every other skinned object as it was."""
    out = []
    skinned = _skinned(root)
    for o in skinned:
        if "greenware_slot" not in o:
            continue
        arms = [m.object.name for m in o.modifiers if m.type == "ARMATURE" and m.object is not None]
        o.data.calc_loop_triangles()
        before = {x.name: x.visible_get() for x in skinned}
        o.hide_viewport = o.hide_render = True
        bpy.context.view_layer.update()
        hidden = {x.name: x.visible_get() for x in skinned}
        o.hide_viewport = o.hide_render = False
        bpy.context.view_layer.update()
        shown = {x.name: x.visible_get() for x in skinned}
        out.append({"name": o["greenware_slot"], "object": o.name, "mesh": o.data.name, "skeleton": arms[0] if len(arms) == 1 else arms,
                    "joints": [g.name for g in o.vertex_groups], "vertices": len(o.data.vertices),
                    "triangles": len(o.data.loop_triangles), "materials": _roles(o.data),
                    "hides": not hidden[o.name] and all(hidden[k] == before[k] for k in before if k != o.name),
                    "shows": shown == before and before[o.name]})
    return out


def _skin(coll, root) -> dict | None:
    """The skeleton and the skin as Blender bends them (M0-20): each bone's parent and head at rest, every vertex
    of the skinned mesh at rest, then at each sample time of the test clip, the scene at that time's frame (as the
    armature's greenware_clip maps it), the evaluated mesh (Blender's own Armature modifier) and the posed bones'
    heads."""
    sk = json.loads(coll["greenware_sidecar"]).get("skeleton")
    if not sk:
        return None
    bound = [m.object for o in _skinned(root) for m in o.modifiers if m.type == "ARMATURE"]
    if len(bound) != len(_skinned(root)) or len(set(bound)) != 1 or not bound[0]:
        raise ValueError("each skinned object needs a modifier linked to the armature")
    arm = bound[0]
    scene = bpy.context.scene
    clip = arm["greenware_clip"]
    action = arm.animation_data.action if arm.animation_data is not None else None
    if action is None or action.name != clip["action"]:
        raise ValueError("the armature's active action is not its test clip")
    bones = [{"name": b.name, "parent": b.parent.name if b.parent else arm.parent.name,
              "head": list(arm.matrix_world @ b.head_local)} for b in arm.data.bones]
    skinned = _skinned(root)
    rest = [list(o.matrix_world @ v.co) for o in skinned for v in o.data.vertices]

    def evaluated() -> list:
        pts = []
        for o in skinned:
            ev = o.evaluated_get(bpy.context.evaluated_depsgraph_get())
            mesh = ev.to_mesh()
            pts += [list(ev.matrix_world @ v.co) for v in mesh.vertices]
            ev.to_mesh_clear()
        return pts

    frame = scene.frame_current
    poses = []
    for t in sk["clip"]["samples_s"]:
        f = clip["frame_start"] + t * clip["fps"]
        scene.frame_set(int(f), subframe=f - int(f))
        pose = {"at": t, "position": evaluated(),
                "bones": {pb.name: list(arm.matrix_world @ pb.head) for pb in arm.pose.bones}}
        sockets = _sockets(_tree(root))
        if sockets:
            pose["sockets"] = sockets
        shapes = _collision(coll)
        if shapes:
            pose["collision"] = shapes
        poses.append(pose)
    scene.frame_set(frame)
    out = {"skinned_by": "engine", "bones": bones, "rest": {"position": rest}, "poses": poses,
           "skeleton": arm.name}
    slots = _slots(root)
    if slots:
        out["slots"] = slots
        out["vertex_ranges"] = [{"slot": o.get("greenware_slot"), "count": len(o.data.vertices)} for o in skinned]
    return out


def _scene_receipt(coll, loaded, out_dir):
    ids = {}

    def identity(data):
        return ids.setdefault(data.session_uid, len(ids))

    rows = []
    for child in coll.children:
        root, = (o for o in child.objects if "greenware_placement" in o)
        meshes = _meshes(_tree(root))
        arms = set()
        slots = {}
        triangles = 0
        for obj in meshes:
            obj.data.calc_loop_triangles()
            triangles += len(obj.data.loop_triangles)
            for modifier in obj.modifiers:
                if modifier.type == "ARMATURE":
                    if modifier.object.parent != root:
                        raise ValueError("A placement points to a different skeleton")
                    arms.add(identity(modifier.object))
                    if "greenware_slot" in obj:
                        slots[obj["greenware_slot"]] = {"node": obj["greenware_node_index"],
                                                        "mesh": obj.data["greenware_scene_mesh"],
                                                        "rig": identity(modifier.object)}
        rows.append({"name": root["greenware_placement"], "node": root["greenware_node_index"],
                     "world": [list(row) for row in root.matrix_world], "triangles": triangles,
                     "meshes": sorted({o.data["greenware_scene_mesh"] for o in meshes}),
                     "geometry": sorted({identity(o.data) for o in meshes}), "rigs": sorted(arms), "slots": slots})
    renderer = _picture(_meshes(coll.all_objects), out_dir / "picture.png")
    views = _sheet_views([], out_dir)
    receipt = {"receipt": "receipt-1", "engine": "blender", "engine_version": bpy.app.version_string,
               "importer": IMPORTER, "asset": coll.name, "placements": rows, "picture": "picture.png",
               "loaded": loaded, "renderer": renderer, "sheet_views": views or None, "sheet_light": _SHEET_LIGHT,
               "skipped": ["full detail only, no gameplay shapes or clips"]}
    (out_dir / "receipt.json").write_text(json.dumps(receipt, indent=2), encoding="utf-8")


def main(bundle: str, out: str) -> None:
    t0 = time.time()
    out_dir = Path(out)
    out_dir.mkdir(parents=True, exist_ok=True)
    for o in list(bpy.data.objects):
        bpy.data.objects.remove(o)
    loaded: list = []  # each GLB Blender's glTF importer read, hashed by the add-on from the bytes it staged
    coll = import_bundle(bundle, loaded)
    bpy.context.view_layer.update()
    if "greenware_scene" in coll:
        return _scene_receipt(coll, loaded, out_dir)
    roots = sorted((o for o in coll.objects if "greenware_level" in o), key=lambda o: o["greenware_level"])
    levels, objects = [], []
    for root in roots:
        level = int(root["greenware_level"])
        # Blender omits viewport-hidden hierarchies from transform evaluation. Observe this level visible.
        level_tree = _tree(root)
        hidden = [o for o in level_tree if o.hide_viewport]
        for o in hidden:
            o.hide_viewport = False
        bpy.context.view_layer.update()
        triangles, materials = 0, []
        for o in _meshes(level_tree):
            mesh = o.data
            mesh.calc_loop_triangles()
            lo, hi = _bounds([o])
            entry = {
                "name": o.name,
                "type": "mesh",
                "level": level,
                "triangles": len(mesh.loop_triangles),
                "bounds": {"min": lo, "max": hi},
                "materials": _roles(mesh),
                "uv_sets": [layer.name for layer in mesh.uv_layers],
            }
            objects.append(entry)
            triangles += entry["triangles"]
            materials += [m for m in entry["materials"] if m not in materials]
        entry = {"level": level, "triangles": triangles, "materials": materials}
        if level > 0:  # level 0's corners are the receipt's own `corners`
            entry["corners"] = {**_corners_of(level_tree), "level": level}
        levels.append(entry)
        for o in hidden:
            o.hide_viewport = True
    bpy.context.view_layer.update()
    level0 = _tree(roots[0])
    lo, hi = _bounds(_meshes(level0))
    renderer = _picture(_meshes(level0), out_dir / "picture.png")
    sheet_views = _sheet_views(roots, out_dir)
    far = {}
    if len(roots) > 1:
        # Blender has no switch of its own: each level keeps where it would show, as greenware_switch_m.
        far = {"switch": {"view": VIEW, "unit": "distance_m", "stored": True,
                          "values": [float(r["greenware_switch_m"][0]) for r in roots[1:]]}}
    played = _gameplay(coll)
    receipt = {
        "receipt": "receipt-1",
        "engine": "blender",
        "engine_version": bpy.app.version_string,
        "importer": IMPORTER,
        "asset": coll.name,
        "part_names": {str(p["id"]): p["group"] for p in json.loads(coll["greenware_sidecar"]).get("parts", [])},
        "levels": levels,
        "objects": objects,
        "bounds": {"min": lo, "max": hi},
        "corners": _corners_of(level0),
        "two_sided": sorted({role for root in roots for o in _meshes(_tree(root))
                             for role, m in zip(_roles(o.data), o.data.materials)
                             if m is not None and not m.use_backface_culling}),
        "materials": _materials(roots),
        "bound": _bound(roots),
        # The project's own materials, by name: the importer binds a role to the one named for it (M1-12).
        "role_list": {m.name: f"{m.name_full} #{m.session_uid}" for m in bpy.data.materials
                      if m.library is None and "greenware_role" not in m},
        "joints": _joints(level0, coll),
        "sockets": _sockets(level0),
        "collision": _collision(coll),
        "gameplay": played,
        "damage": _damage(coll, roots[0]),
        "names": _names(coll, roots),
        # Always there, null when no views were asked: the matrix knows this importer takes part (M2-08).
        "sheet_views": sheet_views or None,
        "sheet_light": {"sun": "a sun of look-1's strength", "sky": "a world of look-1's horizon term", **_SHEET_LIGHT} if _SHEET_LIGHT else None,
        "picture": "picture.png",
        **({"far_pictures": dict(_FAR_PICTURES)} if _FAR_PICTURES else {}),
        "renderer": renderer,
        "loaded": loaded,
        "skipped": [f"project:{ns}" for ns in sorted(played.get("project", {}))],
        "timing_s": round(time.time() - t0, 2),
        **far,
    }
    skin = _skin(coll, roots[0])
    if skin is not None:
        receipt["skin"] = skin
        if len(roots) > 1:
            skin["far"] = []
            for level, root in enumerate(roots[1:], 1):
                hidden = [o for o in _tree(root) if o.hide_viewport]
                try:
                    for o in hidden:
                        o.hide_viewport = False
                    bpy.context.view_layer.update()
                    skin["far"].append({"level": level, **_skin(coll, root)})
                finally:
                    for o in hidden:
                        o.hide_viewport = True
    (out_dir / "receipt.json").write_text(json.dumps(receipt, indent=2), encoding="utf-8")


if __name__ == "__main__":
    args = sys.argv[sys.argv.index("--") + 1:]
    main(*args)
