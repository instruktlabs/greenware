"""A three-bladed wind vane that turns once a second, to bake and instance. Origin at the foot of the mast."""
import math

from greenware import Asset, box, tube

PARAMS = {}


def build(p):
    a = Asset("wind_vane")
    mast = a.bone("mast", at=(0, 0, 0), toward=(0, 0, 1), length=.84)
    rotor = a.bone("rotor", on=mast, toward=(0, -1, 0), length=.065)
    a.material("steel", base_color="#374b57", metallic=.42, roughness=.36)
    a.material("paint", base_color="#db743d", roughness=.55)
    a.part(tube(.84, radius=.022), group="base", material="steel", on=mast)
    a.part(tube(.065, radius=.034), group="head", material="steel", on=rotor)
    for angle in (0, 120, 240):
        t = math.radians(angle)
        a.part(box(.056, .25, .014), group="blades", material="paint", on=rotor,
               at=(-.145 * math.sin(t), .145 * math.cos(t), .065), turn=(12, 0, angle))
    a.skin("base", rigid=mast)
    a.skin(["head", "blades"], rigid=rotor)
    times = [i / 8 for i in range(9)]
    turns = [(0, -math.sin(math.pi * t), 0, math.cos(math.pi * t)) for t in times]
    a.clip("turn", times=times, rotations={rotor: turns})
    return a
