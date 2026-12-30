"""Export two original static GLBs with Trimesh and inspect an offset tuning knob."""
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw
import trimesh as tm

import greenware


def radio(error_mm=0):
    """A portable upright field radio. Dimensions are millimetres until scene export."""
    scene = tm.Scene()
    navy, teal, chrome, coal, amber = "15313c", "3c898b", "c7c4a7", "13212b", "e99137"

    def add(name, geo, xyz, paint, metal=0., *, image=None, uv=None):
        pbr = tm.visual.material.PBRMaterial(name=paint, baseColorFactor=[*bytes.fromhex(paint), 255],
                                            roughnessFactor=.44, metallicFactor=metal, baseColorTexture=image)
        geo.visual = tm.visual.TextureVisuals(material=pbr, uv=uv)
        geo.apply_scale(.001)
        scene.add_geometry(geo, node_name=name, geom_name=name,
                           transform=tm.transformations.translation_matrix(np.array(xyz)*.001))

    def rounded(name, xyz, size, radius, color, metal=0.):
        corners = tm.creation.box(extents=np.subtract(size, 2*radius)).vertices
        points = tm.creation.icosphere(subdivisions=2, radius=radius).vertices
        geo = tm.convex.convex_hull((corners[:, None, :]+points).reshape(-1, 3))
        add(name, geo, xyz, color, metal)

    def disk(name, xyz, radius, depth, paint, metal=0.):
        add(name, tm.creation.cylinder(radius, depth, sections=56), xyz, paint, metal)

    rounded("chassis", (0, 108, 0), (310, 192, 92), 17, teal)
    rounded("faceplate", (0, 108, 42), (298, 181, 13), 6, navy)
    for x in (-102, 102):
        rounded(f"foot{x}", (x, 9, 0), (56, 18, 58), 5, coal)
        rounded(f"handle{x}", (x, 223, 0), (13, 50, 15), 4, chrome, .65)
    rounded("handle-grip", (0, 251, 0), (218, 18, 24), 8, navy)
    for radius, z, color in ((79, 49, chrome), (75, 51, coal)):
        disk(f"speaker{radius}", (-58, 108, z), radius, 5, color, .38)
    for i, y in enumerate(range(-64, 65, 8)):
        width = np.sqrt(72**2 - y**2) * 2
        add(f"grille{i}", tm.creation.box(extents=(width, 3.5, 4)), (-58, 108+y, 55), teal, .3)
    # One real embedded base-colour texture with an asymmetric dial scale.
    scale = Image.new("RGB", (512, 156), "#e4d8b3")
    ink = ImageDraw.Draw(scale)
    for k in range(37):
        px = 21+13*k
        ink.line((px, 22, px, 76 if k%4 == 0 else 47), fill="#123340", width=4)
    ink.line((20, 96, 493, 96), fill="#214053", width=5)
    ink.rectangle((340, 0, 351, 154), fill="#c03418")
    plate = tm.Trimesh(vertices=[(-48,-15,0), (48,-15,0), (-48,15,0), (48,15,0)],
                       faces=[(0,1,2), (1,3,2)], process=False)
    add("dial-scale", plate, (80, 161, 50), "ffffff", image=scale, uv=[[0,0],[1,0],[0,1],[1,1]])
    disk("trim", (80, 91, 50), 37, 5, chrome, .6)
    disk("socket", (80, 91, 53), 33, 4, coal)
    x = 80+error_mm
    disk("tuning", (x, 91, 61), 28, 13, amber, .08)
    add("pointer", tm.creation.box(extents=(3, 15, 1)), (x, 109, 68), coal)
    for i in range(3):
        disk(f"button{i}", (55+i*25, 37, 50), 6, 6, chrome if i else amber)
    return tm.exchange.gltf.export_glb(scene, include_normals=False)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("destination", type=Path)
    out = parser.parse_args().destination
    out.mkdir(parents=True)
    for name, error in (("approved", 0), ("offset", 13)):
        (out / (name+".glb")).write_bytes(radio(error))
    result = greenware.qa_run(asset=out/"offset.glb", reference=out/"approved.glb", scene="product",
                              out=out/"study", holdout=True,
                              studio={"picks": {"front": [[370, 211], [392, 313]]}, "peaks": 3})
    print(result.text())
