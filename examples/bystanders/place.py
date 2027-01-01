"""Decide who stands or sits where, what they wear and what they do, and write it for a game to load.

    python place.py crowd.json [--people 1000] [--faces faces.json] [--garments garments.json]

Places are in metres with +Y up, as in glTF, and `yaw` turns about +Y from facing +Z. Pass the records that
`pictures.py fit` wrote to give everybody a picture of a face and of their clothes. The file then says where those
records are, seen from its own folder.
"""
import argparse
import json
import os
from pathlib import Path
from random import Random

import numpy as np

import greenware.crowd

import wardrobe

# Skin and hair for people without a face picture, for the broad and the slim looks alike.
TONES = ["#c98f6d #2e2420", "#7b4b33 #1d1715", "#dba684 #6b4a2c", "#5b3826 #1a1412", "#e2b294 #52301e", "#a86f4d #251c1a",
         "#c78d66 #1b1617", "#6d422d #2a1d16"]
TOPS = "#b98a2f #6d7f74 #8fa9c4 #4a5361 #a4553f #79657f #506a86 #3f6f68 #c3a78f #8d8f5c #96584f #ded6c6 #2f4858 #7a2f35".split()
BOTTOMS = "#3b4250 #46566e #6b5c49 #3c434f #4c4a55 #2f3338 #7b7466".split()
SHAPES = "jacket", "hoodie", "shirt", "blazer", "jumper", "cardigan", "dungarees", "dress"  # the garment sheet's order


def linear(text):
    return [round(float(v), 4) for v in wardrobe.srgb(text)]


def seats(rows=16, across=60):
    """A stand that faces +Z: `rows` steps, front row first."""
    out = []
    for r in range(rows):
        for c in range(across):
            x = (c - (across - 1) / 2) * .62
            if abs(abs(x) - 6.2) < .7:  # two stairways
                continue
            out.append(((x, r * .42, -r * .86), 0.))
    return out


def standing(rng, focus=(0., 14.), rings=14):
    """Loose rings around what everybody watches, facing it."""
    out = []
    for r in range(rings):
        radius = 11.5 + r * 1.05
        step = .95 / radius
        for k in range(int(3.6 / step)):
            turn = -1.8 + (k + rng.uniform(-.22, .22)) * step + (r % 2) * step / 2
            x, z = focus[0] + np.sin(turn) * radius, focus[1] + np.cos(turn) * radius
            z += rng.uniform(-.2, .2)
            if z < 5 and abs(x) < 20:
                continue
            out.append(((x, 0., z), float(np.arctan2(focus[0] - x, focus[1] - z) + rng.uniform(-.25, .25))))
    return out


def arrange(people, faces=None, garments=None, seed=7):
    rng = Random(seed)
    looks = {(pose, build): [n for n, v in wardrobe.LOOKS.items() if (v[4], v[0]) == (pose, build)]
             for pose in ("sit", "stand") for build in ("broad", "slim")}
    # A face sheet says which faces suit which build. Without one, tones stand in for faces.
    groups = faces["groups"] if faces else {b: list(range(len(TONES))) for b in ("broad", "slim")}
    out = []
    for pose, places in (("sit", seats()), ("stand", standing(rng))):
        share = round(people * (.58 if pose == "sit" else .42))
        if share > len(places):
            raise SystemExit(f"--people {people} needs {share} places to {pose} and there are {len(places)}: "
                             "ask for fewer, or add rows in seats() and rings in standing()")
        places = sorted(rng.sample(places, share), key=lambda p: (p[0][0] ** 2 + (p[0][2] - 14) ** 2))
        half = {"broad": places[::2], "slim": places[1::2]}
        for build, some in half.items():
            if not some:
                continue
            wearing = greenware.crowd.assign([p[0] for p in some], faces=groups[build], outfits=looks[pose, build],
                                             seed=seed, repeat_m=1.2)
            for (place, yaw), who in zip(some, wearing["instances"]):
                look, face, top = wardrobe.LOOKS[who["outfit"]], who["face"], linear(rng.choice(TOPS))
                skin, hair = (faces["tiles"][face]["skin"], faces["tiles"][face]["hair"]) if faces else map(
                    linear, TONES[face].split())
                one_piece = look[1] in ("dress", "dungarees")
                out.append({"x": round(place[0], 3), "y": round(place[1], 3), "z": round(place[2], 3),
                            "yaw": round(yaw, 3), "look": who["outfit"], "seed": round(who["phase"], 4),
                            "size": round(rng.uniform(.93, 1.05), 3),
                            "act": rng.choices(("still", "clap", "cheer"), (2, 5, 4))[0],
                            "top": top, "bottom": top if one_piece else linear(rng.choice(BOTTOMS)),
                            "skin": skin, "hair": hair, "face": face if faces else 0,
                            "garment": SHAPES.index(look[1]) if garments else 0})
    rng.shuffle(out)  # so that the first part of the list is also a crowd
    return out


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("out")
    parser.add_argument("--people", type=int, default=1000)
    parser.add_argument("--faces", type=Path)
    parser.add_argument("--garments", type=Path)
    given = parser.parse_args()
    sheets = [json.loads(f.read_text(encoding="utf-8")) if f else None for f in (given.faces, given.garments)]
    crowd = arrange(given.people, *sheets)
    folder = Path(given.out).resolve().parent
    folder.mkdir(parents=True, exist_ok=True)
    try:
        pictures = {k: Path(os.path.relpath(f.resolve(), folder)).as_posix()
                    for k, f in (("faces", given.faces), ("garments", given.garments)) if f}
    except ValueError:  # Windows has no relative path between two drives
        raise SystemExit(f"Keep the picture sheets on the same drive as {given.out}, so that a page can load both") from None
    Path(given.out).write_text(json.dumps({"schema": 1, "pictures": pictures, "people": crowd}, separators=(",", ":")),
                               encoding="utf-8")
    print(f"{given.out}: {len(crowd)} people")
