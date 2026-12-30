"""A flexible equipment beacon. The independent GLB study inspects only its rest assembly."""
import numpy as np

from greenware import Asset, mesh, tube

PARAMS = {"lamp_radius": .068, "paint": "#EA711C"}


def build(p):
    model = Asset("studio_beacon")
    model.material("frame", base_color="#223C42", roughness=.38, metallic=.32)
    model.material("rubber", base_color="#273135", roughness=.74)
    model.material("brass", base_color="#DAAD54", roughness=.34, metallic=.58)
    model.material("lamp", base_color=p.paint, roughness=.28)
    root = model.bone("base", length=.28)
    head = model.bone("beacon_head", on=root, length=.27)
    model.part(tube(.045, radius=(.13, .112)), on=root, material="frame", group="foot")
    model.part(tube(.014, radius=.116), at=(0, 0, .044), on=root, material="brass", group="fastener")

    # A shared tube with two influences across the flexible joint.
    z, angle = np.meshgrid(np.linspace(.052, .467, 33), np.arange(32)*np.pi/16, indexing="ij")
    radius = .022 + .011*np.exp(-((z-.28)/.045)**2)
    points = np.column_stack(((radius*np.cos(angle)).ravel(), (radius*np.sin(angle)).ravel(), z.ravel()))
    faces = []
    for i in range(32):
        for j in range(32):
            a, b = i*32+j, i*32+(j+1)%32
            faces.extend([(a, b, a+32), (a+32, b, b+32)])
    w = np.clip((points[:, 2]-.218)/.124, 0., 1.)
    hose = mesh(points, faces, weights={"base": 1-w, "beacon_head": w})
    model.part(hose, on=root, group="hose", material="rubber")
    r = p.lamp_radius
    for name, color, at, length, width in [
        ("hub", "frame", .16, .036, (.033, r+.008)),
        ("rim", "brass", .196, .012, r+.01),
        ("lens", "lamp", .208, .09, r),
        ("cap", "frame", .298, .021, (r+.008, r-.003)),
    ]:
        model.part(tube(length, radius=width), on=head, at=(0, 0, at), group=name, material=color)
    for name in ("foot", "fastener"):
        model.skin(name, rigid=root)
    for name in ("hub", "rim", "lens", "cap"):
        model.skin(name, rigid=head)
    q = np.radians(15)/2
    model.clip("Sway", times=[0., .4, .8],
               rotations={"beacon_head": [(0,0,0,1), (0,np.sin(q),0,np.cos(q)), (0,0,0,1)]})
    return model
