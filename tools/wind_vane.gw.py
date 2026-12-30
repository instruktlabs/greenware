"""Small wind-driven workshop indicator for the instanced animation example."""
from math import cos, sin, pi

from greenware import Asset, box, tube

PARAMS = {}


def build(p):
    vane = Asset("wind_vane")
    mast = vane.bone("mast", at=(0, 0, 0), toward=(0, 0, 1), length=.84)
    rotor = vane.bone("rotor", on=mast, toward=(0, -1, 0), length=.065)
    vane.material("steel", base_color="#374b57", metallic=.42, roughness=.36)
    vane.material("paint", base_color="#db743d", roughness=.55)
    vane.part(tube(.84, radius=.022), group="base", material="steel", on=mast)
    vane.part(tube(.065, radius=.034), group="head", material="steel", on=rotor)
    for angle in (0, 120, 240):
        t = pi*angle/180
        vane.part(box(.056, .25, .014), group="blades", material="paint", on=rotor,
                  at=(-.145*sin(t), .145*cos(t), .065), turn=(12, 0, angle))
    vane.skin("base", rigid=mast)
    vane.skin(["head", "blades"], rigid=rotor)
    times = [i/8 for i in range(9)]
    vane.clip("turn", times=times, rotations={rotor: [(0, -sin(pi*t), 0, cos(pi*t)) for t in times]})
    return vane
