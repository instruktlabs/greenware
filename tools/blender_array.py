"""Repeat one still GLB mesh with an editable Geometry Nodes graph, and export the copies as plain triangles.

    blender --background --factory-startup --python-exit-code 1 --python tools/blender_array.py -- \\
        vent.glb out/vent-array --count 6 --offset .54 0 0
"""
import argparse
import math
import sys
from pathlib import Path

import bpy

LIMIT = 512


def repeat(count, offset):
    """A node group that sets copies of its input along a line. Copies and Offset stay editable on the modifier."""
    group = bpy.data.node_groups.new("Repeat along a line", "GeometryNodeTree")
    group.interface.new_socket(name="Geometry", in_out="INPUT", socket_type="NodeSocketGeometry")
    group.interface.new_socket(name="Geometry", in_out="OUTPUT", socket_type="NodeSocketGeometry")
    copies = group.interface.new_socket(name="Copies", in_out="INPUT", socket_type="NodeSocketInt")
    copies.min_value, copies.max_value, copies.default_value = 1, LIMIT, count
    group.interface.new_socket(name="Offset", in_out="INPUT", socket_type="NodeSocketVector").default_value = offset
    given, line, instances, realize, result = nodes = [group.nodes.new(kind) for kind in (
        "NodeGroupInput", "GeometryNodeMeshLine", "GeometryNodeInstanceOnPoints", "GeometryNodeRealizeInstances",
        "NodeGroupOutput")]
    for i, node in enumerate(nodes):
        node.location = (i * 220, 0)
    line.mode = "OFFSET"
    for start, end in ((given.outputs["Copies"], line.inputs["Count"]),
                       (given.outputs["Offset"], line.inputs["Offset"]),
                       (line.outputs["Mesh"], instances.inputs["Points"]),
                       (given.outputs["Geometry"], instances.inputs["Instance"]),
                       (instances.outputs["Instances"], realize.inputs["Geometry"]),
                       (realize.outputs["Geometry"], result.inputs["Geometry"])):
        group.links.new(start, end)
    return group


def main():
    parser = argparse.ArgumentParser(prog="blender_array.py", description="Repeat one still GLB mesh along a line.")
    parser.add_argument("source", type=Path, help="a GLB with one still mesh")
    parser.add_argument("out", type=Path, help="a new folder for array.blend and array.glb")
    parser.add_argument("--count", type=int, required=True, help=f"copies, 1 to {LIMIT}")
    parser.add_argument("--offset", nargs=3, type=float, required=True, metavar=("X", "Y", "Z"),
                        help="metres from one copy to the next, +Z up")
    args = parser.parse_args(sys.argv[sys.argv.index("--") + 1:] if "--" in sys.argv else [])
    if not 1 <= args.count <= LIMIT or not all(map(math.isfinite, args.offset)) or not any(args.offset):
        parser.error(f"--count must be from 1 to {LIMIT}, and --offset must move the copies apart")
    if args.out.exists():
        parser.error("out must be a new folder, so no edited scene is replaced")
    bpy.ops.wm.read_factory_settings(use_empty=True)
    bpy.ops.import_scene.gltf(filepath=str(args.source.resolve()))
    meshes = [thing for thing in bpy.context.scene.objects if thing.type == "MESH"]
    if len(meshes) != 1 or meshes[0].data.shape_keys or bpy.data.armatures or bpy.data.actions:
        raise ValueError("The source must hold one still mesh, without a skeleton, a clip or shape keys")
    thing, = meshes
    # Out of its parents and with its turn and scale in the mesh, so Offset is in metres along the world's axes.
    world = thing.matrix_world.copy()
    thing.parent = None
    thing.matrix_world = world
    bpy.ops.object.select_all(action="DESELECT")
    thing.select_set(True)
    bpy.context.view_layer.objects.active = thing
    bpy.ops.object.transform_apply(location=False, rotation=True, scale=True)
    thing.modifiers.new("Repeat", "NODES").node_group = repeat(args.count, args.offset)
    bpy.context.view_layer.update()
    shown = thing.evaluated_get(bpy.context.evaluated_depsgraph_get()).data
    if len(shown.polygons) != args.count * len(thing.data.polygons):
        raise RuntimeError("Blender did not draw every copy: use the version named in docs/external-modeling.md")
    args.out.mkdir(parents=True)
    bpy.ops.wm.save_as_mainfile(filepath=str((args.out / "array.blend").resolve()))
    bpy.ops.export_scene.gltf(filepath=str((args.out / "array.glb").resolve()), export_format="GLB", export_apply=True,
                              use_selection=True, export_animations=False)


if __name__ == "__main__":
    main()
