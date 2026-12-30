"""Blender 5.2 Geometry Nodes authoring graphs. Import from a Blender script.

All distances use local metres. Apply scale before authoring. No scene reset,
file access, runtime plug-in, or dependency on a particular asset or rig.
"""
import bpy


class _Graph:
    def __init__(self, name):
        tree = bpy.data.node_groups.new(name, "GeometryNodeTree")
        self.tree = tree
        for io in ("INPUT", "OUTPUT"):
            tree.interface.new_socket(name="Geometry", in_out=io, socket_type="NodeSocketGeometry")
        self.start = self.node("NodeGroupInput", -1, 0)

    def node(self, kind, x, y, **attrs):
        node = self.tree.nodes.new(kind)
        node.location = (x * 225, y * 240)
        for key, value in attrs.items():
            setattr(node, key, value)
        return node

    def input(self, name, value, lo, hi):
        kind = "Int" if isinstance(value, int) else "Float"
        slot = self.tree.interface.new_socket(name=name, in_out="INPUT", socket_type="NodeSocket" + kind)
        slot.min_value, slot.max_value, slot.default_value = lo, hi, value
        return self.start.outputs[name]

    def wire(self, source, target):
        if isinstance(source, (float, int)):
            target.default_value = source
        else:
            self.tree.links.new(source, target)

    def math(self, op, x, y, a, b):
        node = self.node("ShaderNodeMath", x, y, operation=op)
        self.wire(a, node.inputs[0])
        self.wire(b, node.inputs[1])
        return node.outputs[0]

    def vector(self, op, x, y, a, b):
        node = self.node("ShaderNodeVectorMath", x, y, operation=op)
        self.wire(a, node.inputs[0])
        self.wire(b, node.inputs["Scale" if op == "SCALE" else 1])
        return node.outputs[0]

    def finish(self, result, x):
        self.wire(result, self.node("NodeGroupOutput", x, 0).inputs[0])
        return self.tree



def guide_family():
    """Distribute coherent child curves around each editable parent spline."""
    g = _Graph("Greenware guide family")
    count = g.input("Strands", 9, 1, 128)
    spread = g.input("Spread", .006, 0., 10.)
    phase = g.input("Rotation", 1.2, -12., 12.)
    copies = g.node("GeometryNodeDuplicateElements", 0, 1, domain="SPLINE")
    g.wire(g.start.outputs[0], copies.inputs["Geometry"])
    g.wire(count, copies.inputs["Amount"])
    # A golden-angle disk, nested so reducing the count retains the first
    # spline at the parent. Lock the roots and progressively fan the tips.
    idx = copies.outputs["Duplicate Index"]
    angle = g.math("MULTIPLY", 1, 2, idx, 2.39996323)
    along = g.node("GeometryNodeSplineParameter", 1, -1).outputs["Factor"]
    theta = g.math("ADD", 3, 2, angle, g.math("MULTIPLY", 2, 1, along, phase))
    ratio = g.math("DIVIDE", 1, 0, idx, count)
    root = g.math("POWER", 2, 0, ratio, .5)
    dist = g.math("MULTIPLY", 3, 0, root, g.math("MULTIPLY", 2, -1, along, spread))
    normal = g.node("GeometryNodeInputNormal", 3, -2).outputs[0]
    tangent = g.node("GeometryNodeInputTangent", 3, -3).outputs[0]
    across = g.vector("CROSS_PRODUCT", 4, -2, tangent, normal)
    a = g.math("COSINE", 4, 2, theta, 0.)
    b = g.math("SINE", 4, 1, theta, 0.)
    u = g.vector("SCALE", 5, 1, normal, a)
    v = g.vector("SCALE", 5, -1, across, b)
    delta = g.vector("SCALE", 7, 0, g.vector("ADD", 6, 0, u, v), dist)
    move = g.node("GeometryNodeSetPosition", 8, 0)
    g.wire(copies.outputs[0], move.inputs[0])
    g.wire(delta, move.inputs["Offset"])
    return g.finish(move.outputs[0], 9)

def tapered_sweep():
    """Open elliptical sweep for cables, plant stems, guides or strand clumps."""
    g = _Graph("Greenware tapered sweep")
    count = g.input("Stations", 48, 3, 512)
    sides = g.input("Sides", 6, 3, 32)
    width = g.input("Radius", .0012, .000001, 10.)
    aspect = g.input("Aspect", .32, .02, 1.)
    tip = g.input("Tip ratio", .08, .01, 1.)
    twist = g.input("Twist radians", .56, -12., 12.)
    sample = g.node("GeometryNodeResampleCurve", 0, 0)
    sample.inputs["Mode"].default_value = "Count"
    g.wire(g.start.outputs[0], sample.inputs["Curve"])
    g.wire(count, sample.inputs["Count"])
    along = g.node("GeometryNodeSplineParameter", 0, 1).outputs["Factor"]
    square = g.math("MULTIPLY", 1, 2, along, along)
    taper = g.math("SUBTRACT", 2, 2, 1., g.math("MULTIPLY", 2, 3, square, g.math("SUBTRACT", 1, 3, 1., tip)))
    roll = g.node("GeometryNodeSetCurveTilt", 4, 0)
    g.wire(sample.outputs[0], roll.inputs[0])
    g.wire(g.math("MULTIPLY", 3, 1, along, twist), roll.inputs["Tilt"])
    ring = g.node("GeometryNodeCurvePrimitiveCircle", 1, -2, mode="RADIUS")
    g.wire(sides, ring.inputs["Resolution"])
    g.wire(width, ring.inputs["Radius"])
    scale = g.node("ShaderNodeCombineXYZ", 2, -1)
    for i, val in enumerate((1., aspect, 1.)):
        g.wire(val, scale.inputs[i])
    flatten = g.node("GeometryNodeTransform", 3, -2)
    g.wire(ring.outputs[0], flatten.inputs[0])
    g.wire(scale.outputs[0], flatten.inputs["Scale"])
    mesh = g.node("GeometryNodeCurveToMesh", 5, 0)
    g.wire(roll.outputs[0], mesh.inputs[0])
    g.wire(flatten.outputs[0], mesh.inputs["Profile Curve"])
    g.wire(taper, mesh.inputs["Scale"])
    return g.finish(mesh.outputs[0], 6)


def masked_fairing(attribute="influence"):
    """Two-pass, shrinkage-compensated fairing on a point float mask in [0,1].

    Set the mask to zero on boundaries and at protected contacts. No topology
    changes. Neighbour averaging still samples the protected positions.
    """
    g = _Graph("Greenware masked fairing")
    strength = g.input("Strength", .6, 0., 1.)
    restore = g.input("Compensation", .76, 0., 1.)
    iterations = g.input("Iterations", 2, 1, 12)
    mask = g.node("GeometryNodeInputNamedAttribute", 0, -2, data_type="FLOAT")
    mask.inputs["Name"].default_value = attribute
    gain = g.math("MULTIPLY", 1, -2, strength, mask.outputs["Attribute"])
    undo = g.math("MULTIPLY", 3, -2, gain, g.math("MULTIPLY", 2, -3, restore, -1.))
    current = g.start.outputs[0]
    for i, amount in enumerate((gain, undo)):
        x = i * 4
        position = g.node("GeometryNodeInputPosition", x, 2).outputs[0]
        blur = g.node("GeometryNodeBlurAttribute", x+1, 1, data_type="FLOAT_VECTOR")
        g.wire(position, blur.inputs["Value"])
        g.wire(iterations, blur.inputs["Iterations"])
        delta = g.vector("SUBTRACT", x+2, 1, blur.outputs["Value"], position)
        move = g.node("GeometryNodeSetPosition", x+3, 0)
        g.wire(current, move.inputs[0])
        g.wire(g.vector("SCALE", x+2, -1, delta, amount), move.inputs["Offset"])
        current = move.outputs[0]
    return g.finish(current, 8)


def attach(obj, tree, **controls):
    """Attach a live graph with per-object overrides."""
    slots = {s.name: s for s in tree.interface.items_tree if s.item_type == "SOCKET"
             and s.in_out == "INPUT" and s.socket_type in {"NodeSocketFloat", "NodeSocketInt"}}
    for name, value in controls.items():
        slot = slots[name]
        if type(value) not in (int, float) or not slot.min_value <= value <= slot.max_value:
            raise ValueError(name)
        if slot.socket_type == "NodeSocketInt" and type(value) is not int:
            raise ValueError(name)
    modifier = obj.modifiers.new(tree.name, "NODES")
    modifier.node_group = tree
    for name, value in controls.items():
        modifier.properties.inputs[slots[name].identifier]["value"] = value
    obj.update_tag()
    return modifier


def bake_offset(obj):
    """Return local xyz offsets for a topology-preserving mesh modifier stack."""
    import numpy as np
    if obj.type != "MESH":
        raise ValueError("A mesh is required")
    bpy.context.view_layer.update()
    evaluated = obj.evaluated_get(bpy.context.evaluated_depsgraph_get())
    mesh = evaluated.to_mesh()
    try:
        base = obj.data
        if (len(mesh.vertices) != len(base.vertices)
                or len(mesh.polygons) != len(base.polygons)
                or any(tuple(p.vertices) != tuple(q.vertices)
                       for p, q in zip(mesh.polygons, base.polygons))):
            raise ValueError("Vertex count or polygon order changed")
        def coords(data):
            xyz = np.empty(len(data.vertices) * 3, np.float32)
            data.vertices.foreach_get("co", xyz)
            return xyz.reshape(-1, 3)
        result = coords(mesh) - coords(base)
        if not np.isfinite(result).all():
            raise ValueError("Non-finite displacement")
        return result
    finally:
        evaluated.to_mesh_clear()


if __name__ == "__main__":
    import sys
    from pathlib import Path

    target, = sys.argv[sys.argv.index("--") + 1:]
    path = Path(target).resolve()
    if path.suffix.lower() != ".blend" or path.exists():
        raise ValueError("Supply a fresh .blend library path")
    graphs = {tapered_sweep(), masked_fairing(), guide_family()}
    for graph in graphs:
        graph.asset_mark()
    bpy.data.libraries.write(str(path), graphs, fake_user=True)
