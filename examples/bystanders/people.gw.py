"""Background adults for a crowd: a row of dressed people, standing and seated, each at three levels of detail."""
import numpy as np

import wardrobe
from greenware import Asset, declare, mesh, replaces
from greenware.measure.exposure import exposure

PARAMS = {
    "only": declare.choice("all", ["all", *wardrobe.LOOKS], describe="build one look for a closer view"),
    "shade": declare.number(.8, 0, 1),
    "spacing": declare.number(.9, .7, 2, unit="m"),
}
GROUPS = "near", "middle", "far"


def contact_shade(pieces, strength):
    """How much each vertex is hidden by the rest of the person and by the floor: 1 is open, less is darker."""
    points = [np.round(a["points"], 5) for a in pieces]
    start = np.cumsum([0] + [len(p) for p in points])
    faces = [a["faces"] + s for a, s in zip(pieces, start)]
    floor = np.array([[-2, -2, 0], [2, -2, 0], [2, 2, 0], [-2, 2, 0.]])
    solid = np.vstack(points + [floor])
    faces = np.vstack(faces + [np.array([[0, 1, 2], [0, 2, 3]]) + start[-1]])
    sites, normals = np.vstack(points), np.round(np.vstack([a["normals"] for a in pieces]), 4)
    seen = exposure(solid, faces, np.maximum(sites, (-9, -9, .004)), normals, radius=.4, bias=.003, samples=256)
    shade = 1 - strength * (1 - seen.visibility)
    return np.split(shade, start[1:-1])


def build(p):
    names = list(wardrobe.LOOKS) if p.only == "all" else [p.only]
    a = Asset("people")
    for i, name in enumerate(names):
        a.material(name, base_color="#ffffff", roughness=.86)
        x = round((i - (len(names) - 1) / 2) * p.spacing, 4)
        for level, group in enumerate(GROUPS):
            pieces = wardrobe.person(name, level)
            for piece, shade in zip(pieces, contact_shade(pieces, p.shade)):
                part = a.part(mesh(piece["points"], piece["faces"], normals=piece["normals"],
                                   colors=np.clip(piece["tint"] * shade[:, None], 0, 1),
                                   values={"matter": piece["matter"], "limb": piece["limb"], "follow": piece["follow"],
                                           "front": piece["front"], "shade": shade}),
                              group=group, material=name, at=(x, 0, 0))
                if level == 0 and piece is pieces[0]:
                    # Where the person stands, and the joints that a game turns.
                    a.attach(name, on=part)
                    for joint, at in wardrobe.RIG[wardrobe.LOOKS[name][4]].items():
                        a.attach(f"{name}_{joint}", on=part, at=at)
    a.levels(3, middle=replaces("near", 1, until=2), far=replaces("middle", 2))
    return a
