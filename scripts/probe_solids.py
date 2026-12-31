"""M2-09. Run once per adapter in a fresh process and an otherwise empty environment.

Use Python 3.11 or 3.13 with build123d==0.14.0, or cadquery-ocp-novtk==8.0.1.2.0.
The kernel branch uses no other modules from the full toolkit. Coordinates are mm.
"""

import argparse
import hashlib
import importlib.metadata
import json
from pathlib import Path
import platform
import struct
import sys
import time


def packages():
    result = {}
    for dist in importlib.metadata.distributions():
        files = (f for f in dist.files or () if "__pycache__" not in f.parts)
        result[dist.name.lower()] = {
            "version": dist.version,
            "bytes": sum(f.locate().stat().st_size for f in files if f.locate().is_file()),
        }
    return result


def direct(cut, fillet):
    from OCP.BRepAlgoAPI import BRepAlgoAPI_Cut
    from OCP.BRepFilletAPI import BRepFilletAPI_MakeChamfer, BRepFilletAPI_MakeFillet
    from OCP.BRepPrimAPI import BRepPrimAPI_MakeBox, BRepPrimAPI_MakeCylinder
    from OCP.gp import gp_Ax2, gp_Dir, gp_Pnt
    from OCP.TopAbs import TopAbs_EDGE
    from OCP.TopExp import TopExp_Explorer
    from OCP.TopoDS import TopoDS

    solid = BRepPrimAPI_MakeBox(80, 60, 20).Shape()
    if cut:
        axis = gp_Ax2(gp_Pnt(40, 30, -5), gp_Dir(0, 0, 1))
        tool = BRepPrimAPI_MakeCylinder(axis, 10, 30).Shape()
        solid = BRepAlgoAPI_Cut(solid, tool).Shape()
    edges = []
    scan = TopExp_Explorer(solid, TopAbs_EDGE)
    while scan.More():
        edge = TopoDS.Edge(scan.Current())
        if not any(edge.IsSame(other) for other in edges):
            edges.append(edge)
        scan.Next()
    op = (BRepFilletAPI_MakeFillet if fillet else BRepFilletAPI_MakeChamfer)(solid)
    for edge in edges:
        op.Add(3, edge)
    op.Build()
    assert op.IsDone()
    return op.Shape()


def toolkit(cut, fillet):
    from build123d import Plane, Solid

    solid = Solid.make_box(80, 60, 20)
    if cut:
        solid = solid.cut(Solid.make_cylinder(10, 30, Plane((40, 30, -5))))
    edges = solid.edges()
    return (solid.fillet(3, edges) if fillet else solid.chamfer(3, None, edges)).wrapped


def tessellate(solid, angle):
    from OCP.BRep import BRep_Tool
    from OCP.BRepCheck import BRepCheck_Analyzer
    from OCP.BRepMesh import BRepMesh_IncrementalMesh
    from OCP.BRepTools import BRepTools
    from OCP.TopAbs import TopAbs_FACE, TopAbs_REVERSED
    from OCP.TopExp import TopExp_Explorer
    from OCP.TopLoc import TopLoc_Location
    from OCP.TopoDS import TopoDS

    assert not solid.IsNull() and BRepCheck_Analyzer(solid).IsValid()
    BRepTools.Clean_s(solid)
    mesh = BRepMesh_IncrementalMesh(solid, 2 * angle, False, angle, False)
    assert mesh.IsDone()
    vertices, triangles = [], []
    scan = TopExp_Explorer(solid, TopAbs_FACE)
    while scan.More():
        face = TopoDS.Face(scan.Current())
        location = TopLoc_Location()
        poly = BRep_Tool.Triangulation_s(face, location)
        start = len(vertices) - 1
        for i in range(1, poly.NbNodes() + 1):
            p = poly.Node(i).Transformed(location.Transformation())
            vertices.append(tuple(v / 1000 for v in (p.X(), p.Y(), p.Z())))
        for i in range(1, poly.NbTriangles() + 1):
            a, b, c = poly.Triangle(i).Get()
            if face.Orientation() == TopAbs_REVERSED:
                b, c = c, b
            triangles.append((start + a, start + b, start + c))
        scan.Next()
    assert vertices and triangles
    return vertices, triangles


def hashes(data, fmt):
    return hashlib.sha256(b"".join(struct.pack("<3" + fmt, *p) for p in data)).hexdigest()


def run(adapter):
    started = time.perf_counter()
    if adapter == "toolkit":
        import build123d  # noqa: F401
        make = toolkit
    else:
        import OCP  # noqa: F401
        assert "build123d" not in sys.modules
        make = direct
    result = {"import_s": time.perf_counter() - started, "cases": {}}
    for cut in (False, True):
        for fillet in (True, False):
            name = ("cut" if cut else "box") + ("_fillet" if fillet else "_chamfer")
            start = time.perf_counter()
            shape = make(cut, fillet)
            case = {"solid_s": time.perf_counter() - start, "levels": []}
            for angle in (0.25, 0.50, 1.00):
                start = time.perf_counter()
                vertices, tris = tessellate(shape, angle)
                case["levels"].append({
                    "mesh_s": time.perf_counter() - start,
                    "angle": angle, "vertices": len(vertices), "triangles": len(tris),
                    "f64": hashes(vertices, "d"), "f32": hashes(vertices, "f"),
                    "indices": hashes(tris, "I"),
                    **{f"round_{n}": hashes([[round(x, n) + 0. for x in p] for p in vertices], "f")
                       for n in (6, 7, 8, 9, 10, 11, 12)},
                })
            counts = [v["triangles"] for v in case["levels"]]
            assert counts == sorted(counts, reverse=True)
            if cut or fillet:
                assert counts[-1] < counts[0]
            result["cases"][name] = case
    if adapter == "kernel":
        assert "build123d" not in sys.modules
    result.update(python=platform.python_version(), platform=platform.system(),
                  adapter=adapter, packages=packages())
    return result


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("adapter", choices=("toolkit", "kernel"))
    cli.add_argument("out", type=Path)
    args = cli.parse_args()
    report = run(args.adapter)
    args.out.parent.mkdir(exist_ok=True, parents=True)
    args.out.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(report["platform"], report["python"], args.adapter, report["import_s"],
          len(report["packages"]), sum(p["bytes"] for p in report["packages"].values()))
