"""Bane. Fan art of a third-party character, with no license claimed or given. See README.md.

A masked, clothed figure with a full skeleton and nine actions. assembly.py gathers the pieces, figure_rig.py binds
them to the bones, and direct.py holds the motion.
"""
from assembly import build_asset
from direct import DURATIONS, tracks

PARAMS = {
    "section": "all",     # or torso, legs, portrait or hands, or several with commas between them
    "wardrobe": True,     # the mask, vest, belt, trousers, boots and wrist guard
    "finish": "pbr",      # study gives each material one flat colour and builds faster
    "rigged": True,       # False leaves out the skeleton and the actions
}


def build(p):
    a = build_asset(p)
    if p.rigged:
        for name in DURATIONS:
            if name == "Reel":
                continue  # a longer routine that strings the others together, for filming
            times, rotations, translations = tracks(name)
            a.clip(name, times=times, rotations=rotations, translations=translations)
    return a
