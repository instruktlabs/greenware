"""Bench fan with one replaceable blade and two authored clips."""
from math import cos, sin, pi

from greenware import Asset, bevel, box, declare, tube

PARAMS = {
    "blade": declare.number(.176, .12, .32, unit="m", describe="Length of the replacement blade."),
    "stand": declare.number(.022, .012, .05, unit="m", describe="Stand radius."),
}


def build(p):
    fan = Asset("rotor")
    base = fan.bone("stand", at=(0, 0, 0), toward=(0, 0, 1), length=.45)
    axle = fan.bone("axle", on=base, toward=(0, -1, 0), length=.10)
    fan.material("steel", base_color="#518996", metallic=.4, roughness=.4)
    fan.material("copper", base_color="#fa833e", metallic=.3, roughness=.4)
    fan.material("cream", base_color="#ffefb5", roughness=.45)
    fan.part(tube(.45, radius=p.stand), group="stand", material="steel", on=base)
    fan.part(tube(.1, radius=.054), group="hub", material="steel", on=axle)
    fan.part(tube(.012, radius=.032), group="hub", material="cream", on=axle, at=(0, 0, .10))
    for i in range(4):
        angle = 90*i
        length = p.blade if i == 0 else .256
        tag = "replacement" if i == 0 else "fixed"

        def add(width, height, depth, distance, offset, material):
            t = pi*angle/180
            fan.part(bevel(box(width, height, depth), width=.002, segments=1),
                     group=tag, material=material, on=axle,
                     at=(-distance*sin(t), distance*cos(t), .078+offset), turn=(0, 0, angle))

        add(.082, length, .018, .026+length/2, 0., "copper")
        add(.082, .012, .006, .006+length, .011, "cream")
        add(.082, .006, .006, -.008+length, .011, "cream")
    fan.skin("stand", rigid=base)
    fan.skin(["hub", "replacement", "fixed"], rigid=axle)
    times = [i/8 for i in range(9)]
    for name, angles in (("turn", [pi*t for t in times]), ("return", [-.75*pi*t*t for t in times])):
        fan.clip(name, times=times, rotations={axle: [(0, -sin(t), 0, cos(t)) for t in angles]})
    return fan
