"""Move open guide paths through Blender: metres, +Z up, one Bezier curve per name.

Make a scene to edit, then export the curves from the scene you saved:

    blender --background --factory-startup --python-exit-code 1 --python tools/blender_guides.py -- \\
        --controls controls.json --blend guides.blend --out before.json
    blender --background edited.blend --python-exit-code 1 --python tools/blender_guides.py -- --out edited.json
"""
import argparse
import json
import math
import os
import sys
from pathlib import Path

import bpy
from mathutils.geometry import interpolate_bezier

TAG = "greenware_guide"


def names_once(pairs):
    """JSON keeps the last of two equal keys. Here that would lose a guide without a word."""
    paths = dict(pairs)
    if len(paths) != len(pairs):
        raise ValueError("Two guides in the controls file have the same name")
    return paths


def check(name, points):
    if not name.strip() or not isinstance(points, list) or len(points) < 2 or not all(
            isinstance(p, list) and len(p) == 3 and all(type(x) in (int, float) and math.isfinite(x) for x in p)
            for p in points):
        raise ValueError(f"Guide {name!r} needs a name and two or more [x, y, z] points")
    if all(math.dist(p, points[0]) < 1e-9 for p in points):
        raise ValueError(f"Guide {name!r} has no length")


def draw(paths, resolution):
    if not isinstance(paths, dict) or not paths:
        raise ValueError("The controls file must map names to lists of [x, y, z] points")
    for name, points in paths.items():
        check(name, points)
        curve = bpy.data.curves.new(name, type="CURVE")
        curve.dimensions, curve.resolution_u = "3D", resolution
        spline = curve.splines.new("BEZIER")
        spline.bezier_points.add(len(points) - 1)
        for knot, point in zip(spline.bezier_points, points):
            knot.co = point
            knot.handle_left_type = knot.handle_right_type = "AUTO"
        guide = bpy.data.objects.new(name, curve)
        if guide.name != name:
            raise ValueError(f"Blender cannot keep the guide name {name!r}: make it shorter")
        guide[TAG] = True
        bpy.context.collection.objects.link(guide)


def sample(resolution):
    """Points along every tagged curve, in world space, so a moved or scaled object exports where it is seen."""
    bpy.context.view_layer.update()
    paths = {}
    for guide in bpy.context.scene.objects:
        if not guide.get(TAG):
            continue
        splines = guide.data.splines if guide.type == "CURVE" else ()
        if len(splines) != 1 or splines[0].type != "BEZIER" or splines[0].use_cyclic_u:
            raise ValueError(f"Guide {guide.name!r} needs one open Bezier spline")
        if guide.modifiers or guide.data.shape_keys:
            raise ValueError(f"Apply or remove the modifiers and shape keys on guide {guide.name!r}")
        if guide.name in paths:
            raise ValueError(f"Two guides are named {guide.name!r}")
        knots = splines[0].bezier_points
        points = [knots[0].co]
        for a, b in zip(knots, knots[1:]):
            points += interpolate_bezier(a.co, a.handle_right, b.handle_left, b.co, resolution + 1)[1:]
        paths[guide.name] = [list(guide.matrix_world @ point) for point in points]
        check(guide.name, paths[guide.name])
    if not paths:
        raise ValueError(f"No curve has the custom property {TAG}")
    return paths


def main():
    parser = argparse.ArgumentParser(prog="blender_guides.py", description="Make or export named guide curves.")
    parser.add_argument("--out", type=Path, required=True, help="the JSON to write; an earlier one is replaced")
    parser.add_argument("--controls", type=Path, help="JSON of names and points to draw as new curves")
    parser.add_argument("--blend", type=Path, help="the new scene to save the drawn curves in")
    parser.add_argument("--resolution", type=int, default=12, help="samples between two knots, 2 to 128")
    args = parser.parse_args(sys.argv[sys.argv.index("--") + 1:] if "--" in sys.argv else [])
    if not 2 <= args.resolution <= 128:
        parser.error("--resolution must be from 2 to 128")
    if args.out.suffix.lower() != ".json" or not args.out.parent.is_dir():
        parser.error("--out must be a .json file in a folder that exists")
    if args.controls and args.controls.resolve() == args.out.resolve():
        parser.error("--out would replace the controls file: give another name")
    if bool(args.controls) != bool(args.blend):
        parser.error("--controls and --blend go together. To export an edited scene, give its .blend to Blender "
                     "before --python")
    if args.controls:
        if args.blend.suffix.lower() != ".blend" or args.blend.exists() or not args.blend.parent.is_dir():
            parser.error("--blend must be a new .blend file in a folder that exists, so no edited scene is replaced")
        bpy.ops.wm.read_factory_settings(use_empty=True)
        draw(json.loads(args.controls.read_text(encoding="utf-8-sig"), object_pairs_hook=names_once), args.resolution)
    paths = sample(args.resolution)
    if args.blend:
        bpy.ops.wm.save_as_mainfile(filepath=str(args.blend.resolve()))
    # Write beside the destination first, so a failure leaves the last export whole.
    part = args.out.with_name(args.out.name + ".part")
    part.write_text(json.dumps(paths, sort_keys=True, allow_nan=False) + "\n", encoding="utf-8", newline="\n")
    os.replace(part, args.out)
    print(f"{len(paths)} guides in {args.out}")


if __name__ == "__main__":
    main()
