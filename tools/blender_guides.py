"""Blender background bridge for named, open Bezier guides in metres, Z up.

Create an editable scene using --controls paths.json --blend guides.blend or
open a previously saved .blend before this script to export edited curves.
"""
import argparse
import json
import math
from pathlib import Path
import sys
from tempfile import NamedTemporaryFile

import bpy
from mathutils.geometry import interpolate_bezier


def named(pairs):
    paths = {}
    for name, points in pairs:
        if not name.strip() or name in paths:
            raise ValueError(f"Empty or duplicate guide name {name!r}")
        paths[name] = points
    return paths


def validate(name, points):
    if (not name.strip() or not isinstance(points, list) or len(points) < 2 or
            any(not isinstance(v, list) or len(v) != 3 or
                not all(type(x) in (int, float) and math.isfinite(x) for x in v)
                for v in points)):
        raise ValueError(f"Expected at least two finite 3D points for guide {name!r}")
    if all(math.dist(v, points[0]) < 1.e-10 for v in points[1:]):
        raise ValueError(f"Guide {name!r} has no length")


def build(paths, resolution):
    if not isinstance(paths, dict) or not paths:
        raise ValueError("Supply named paths in a JSON object")
    for name, points in paths.items():
        validate(name, points)
        data = bpy.data.curves.new(name, type='CURVE')
        data.dimensions = '3D'
        data.resolution_u = resolution
        spline = data.splines.new('BEZIER')
        spline.bezier_points.add(len(points) - 1)
        for pt, p in zip(spline.bezier_points, points):
            pt.co = p
            pt.handle_left_type = pt.handle_right_type = 'AUTO'
        obj = bpy.data.objects.new(name, data)
        if obj.name != name:
            raise ValueError(f"Guide name collided or is too long: {name}")
        bpy.context.collection.objects.link(obj)
        obj['greenware_guide'] = True
    bpy.context.view_layer.update()


def sample(resolution):
    paths = {}
    bpy.context.view_layer.update()
    for obj in bpy.context.scene.objects:
        if not obj.get('greenware_guide'):
            continue
        if (obj.type != 'CURVE' or len(obj.data.splines) != 1 or
                obj.data.splines[0].type != 'BEZIER' or obj.data.splines[0].use_cyclic_u):
            raise ValueError(f"{obj.name} needs one open Bezier spline")
        if obj.modifiers or obj.data.shape_keys:
            raise ValueError(f"Bake or remove modifiers and shape keys on {obj.name} before sampling")
        if obj.name in paths:
            raise ValueError(f"Duplicate guide name {obj.name!r}")
        pts = obj.data.splines[0].bezier_points
        if len(pts) < 2:
            raise ValueError(f"Guide {obj.name!r} needs at least two knots")
        samples = []
        for a, b in zip(pts[:-1], pts[1:]):
            p = interpolate_bezier(a.co, a.handle_right, b.handle_left, b.co, resolution + 1)
            samples.extend(list(obj.matrix_world @ v) for v in p[:-1])
        samples.append(list(obj.matrix_world @ pts[-1].co))
        validate(obj.name, samples)
        paths[obj.name] = samples
    if not paths:
        raise ValueError("No curves marked greenware_guide")
    return paths


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--controls', type=Path)
    parser.add_argument('--blend', type=Path)
    parser.add_argument('--out', type=Path, required=True)
    parser.add_argument('--resolution', type=int, default=12)
    args = parser.parse_args(sys.argv[sys.argv.index('--')+1:])
    if not 2 <= args.resolution <= 128:
        parser.error("Resolution must be between 2 and 128")
    scene = Path(bpy.data.filepath) if bpy.data.filepath else None
    if args.out.suffix.lower() != ".json" or not args.out.parent.is_dir():
        parser.error("Choose an output .json file in an existing directory")
    if any(path and path.resolve() == args.out.resolve() for path in (args.controls, args.blend, scene)):
        parser.error("Output JSON needs a separate path")
    if args.controls:
        if scene:
            parser.error("Use --factory-startup to build new curves. Omit --controls to read a scene.")
        if args.blend and (args.blend.suffix.lower() != ".blend" or args.blend.exists()
                           or not args.blend.parent.is_dir()):
            parser.error("Choose a new .blend path in an existing directory to preserve artist edits")
        paths = json.loads(args.controls.read_text(encoding="utf-8-sig"), object_pairs_hook=named)
        bpy.ops.wm.read_factory_settings(use_empty=True)
        build(paths, args.resolution)
    elif args.blend:
        parser.error("To read an edited file, pass it to Blender before --python")
    paths = sample(args.resolution)
    text = json.dumps(paths, sort_keys=True, allow_nan=False) + '\n'
    if args.blend:
        status = bpy.ops.wm.save_as_mainfile(filepath=str(args.blend.resolve()))
        if 'FINISHED' not in status:
            raise RuntimeError(f"Blender could not save {args.blend}")
    # Replace only a finished export. A failed bake must leave the previous one intact.
    with NamedTemporaryFile(dir=args.out.parent, delete=False) as temp:
        path = Path(temp.name)
    try:
        path.write_text(text, encoding='utf-8', newline='\n')
        path.replace(args.out)
    finally:
        path.unlink(missing_ok=True)
    print(f"Exported {len(paths)} open guides to {args.out}")


if __name__ == "__main__":
    main()
