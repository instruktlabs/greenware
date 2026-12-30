"""Repeat a single static GLB mesh with editable Geometry Nodes, then realize a delivery copy."""
import argparse
import json
import math
from pathlib import Path
import sys

import bpy


def assemble(source, out, count, offset):
    if not 1 <= count <= 512 or not all(map(math.isfinite, offset)) or not any(offset):
        raise ValueError("Use 1 to 512 copies and a finite nonzero metre offset")
    if out.exists():
        raise ValueError("Choose a fresh output directory")
    if bpy.data.filepath:
        raise ValueError("Start from --factory-startup")
    with source.open("rb") as f:
        header = f.read(20)
        if header[:4] != b"glTF" or header[16:] != b"JSON":
            raise ValueError("Expected an embedded binary glTF")
        doc = json.loads(f.read(int.from_bytes(header[12:16], "little")))
    if doc.get("animations") or doc.get("skins") or any("uri" in r for group in ("buffers", "images")
                                                          for r in doc.get(group, [])):
        raise ValueError("Use a self-contained static source")
    bpy.ops.wm.read_factory_settings(use_empty=True)
    bpy.ops.import_scene.gltf(filepath=str(source.resolve()))
    meshes = [o for o in bpy.context.scene.objects if o.type == "MESH"]
    if len(meshes) != 1 or meshes[0].data.shape_keys:
        raise ValueError("Supply one static mesh with no shape targets")
    obj = meshes[0]
    world = obj.matrix_world.copy()
    obj.parent = None
    obj.matrix_world = world
    bpy.ops.object.select_all(action="DESELECT")
    obj.select_set(True)
    bpy.context.view_layer.objects.active = obj
    bpy.ops.object.transform_apply(location=False, rotation=True, scale=True)
    group = bpy.data.node_groups.new("Greenware repetition", "GeometryNodeTree")
    group.interface.new_socket(name="Geometry", in_out="INPUT", socket_type="NodeSocketGeometry")
    group.interface.new_socket(name="Geometry", in_out="OUTPUT", socket_type="NodeSocketGeometry")
    copies = group.interface.new_socket(name="Copies", in_out="INPUT", socket_type="NodeSocketInt")
    copies.min_value, copies.max_value, copies.default_value = 1, 512, count
    delta = group.interface.new_socket(name="Offset", in_out="INPUT", socket_type="NodeSocketVector")
    delta.default_value = offset

    def add(kind, x, y):
        node = group.nodes.new(kind)
        node.location = (x, y)
        return node

    start = add("NodeGroupInput", -640, 0)
    line = add("GeometryNodeMeshLine", -410, 275)
    line.mode = "OFFSET"
    instances = add("GeometryNodeInstanceOnPoints", -160, 230)
    realize = add("GeometryNodeRealizeInstances", 90, 230)
    finish = add("NodeGroupOutput", 300, 230)
    link = group.links.new
    link(start.outputs["Copies"], line.inputs["Count"])
    link(start.outputs["Offset"], line.inputs["Offset"])
    link(line.outputs["Mesh"], instances.inputs["Points"])
    link(start.outputs["Geometry"], instances.inputs["Instance"])
    link(instances.outputs["Instances"], realize.inputs["Geometry"])
    link(realize.outputs["Geometry"], finish.inputs["Geometry"])
    modifier = obj.modifiers.new("Greenware repetition", "NODES")
    modifier.node_group = group
    bpy.context.view_layer.update()
    evaluated = obj.evaluated_get(bpy.context.evaluated_depsgraph_get())
    if len(evaluated.data.polygons) != count*len(obj.data.polygons):
        raise ValueError("Unexpected realized polygon count")
    out.mkdir()
    if "FINISHED" not in bpy.ops.wm.save_as_mainfile(filepath=str((out/"array.blend").resolve())):
        raise RuntimeError("Cannot save live Geometry Nodes source")
    result = bpy.ops.export_scene.gltf(filepath=str((out/"array.glb").resolve()), export_format="GLB",
                                      export_apply=True, use_selection=True, export_animations=False)
    if "FINISHED" not in result:
        raise RuntimeError("Cannot export evaluated mesh")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument("out", type=Path)
    parser.add_argument("--count", type=int, required=True)
    parser.add_argument("--offset", nargs=3, type=float, required=True)
    assemble(**vars(parser.parse_args(sys.argv[sys.argv.index("--")+1:])))
