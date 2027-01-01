"""A figure stays visible and clickable in three.js wherever its bones go.

three.js measures a skinned mesh once, in the pose it first meets. A clip, a game's own pose or a moved placement then
carries the figure out of that sphere. It vanished in the middle of the view, and a click on it missed."""
import subprocess
from pathlib import Path

from conftest import ROOT
from helpers.three_ways import sdk

RUNNER = """from greenware import Asset, box, drop


def build(p):
    a = Asset("runner")
    hips = a.bone("hips", at=(0, 0, .95), toward=(0, 0, 1), length=.2, role="hips")
    chest = a.bone("chest", on=hips, length=.4, role="chest")
    head = a.bone("head", on=chest, length=.25, role="head")
    a.material("skin", base_color=(.8, .45, .2))
    a.part(box(.34, .2, .24), on=hips, group="hips", material="skin")
    a.part(box(.4, .24, .4), on=chest, at=(0, 0, .2), group="chest", material="skin")
    a.part(box(.2, .22, .24), on=head, at=(0, 0, .12), group="head", material="skin")
    a.part(box(.1, .02, .04), on=head, at=(0, -.12, .15), group="visor", material="skin")
    for side, s in (("left", 1), ("right", -1)):
        leg = a.bone(f"{side}_leg", on=hips, at=(.1 * s, 0, 0), toward=(0, 0, -1), length=.95)
        a.part(box(.14, .16, .93), on=leg, at=(0, 0, .47), group=f"{side}_leg", material="skin")
        arm = a.bone(f"{side}_arm", on=chest, at=(.26 * s, 0, .36), toward=(0, 0, -1), length=.7)
        a.part(box(.1, .1, .7), on=arm, at=(0, 0, .35), group=f"{side}_arm", material="skin")
    a.levels(2, visor=drop(1), blend=True)
    a.clip("dash", times=[0, .5, 1], translations={"hips": [(0, 0, 0), (0, -2.5, .2), (0, -5, 0)]})
    return a
"""
YARD = """from greenware import Scene


def build(p):
    s = Scene("yard")
    s.place(s.asset("runner.gw.py"), at=(0, 0, 0))
    return s
"""


def test_a_figure_stays_visible_and_clickable_wherever_its_bones_go(workspace):
    Path("programs/runner.gw.py").write_text(RUNNER, encoding="utf-8")
    Path("programs/yard.scene.gw.py").write_text(YARD, encoding="utf-8")
    built = [sdk("build", program=f"programs/{name}", out=f"out/{name}") for name in ("runner.gw.py", "yard.scene.gw.py")]
    assert not any("error" in b for b in built), built
    check = subprocess.run(["node", str(ROOT / "tests/engines/three_moving_figures.mjs"),
                            *(str(Path(b["bundle"]).resolve()) for b in built)],
                           capture_output=True, text=True, timeout=90)
    assert check.returncode == 0, check.stderr
