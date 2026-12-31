"""Use a family of open guides to grow a small potted plant. Origin on the shelf."""
import numpy as np

from greenware import Asset, cylinder, geom, mesh, revolve

PARAMS = {}


def build(p):
    plant = Asset("guide_plant")
    plant.material("ceramic", base_color="#b45134", roughness=.68)
    plant.material("soil", base_color="#39271f", roughness=1.)
    plant.part(revolve([(0, 0), (.071, 0), (.073, .002), (.093, .107), (.100, .108),
                        (.100, .125), (.098, .127), (.089, .127), (.087, .125),
                        (.082, .092), (.064, .014), (0, .014)], sides=64),
               group="pot", material="ceramic")
    plant.part(cylinder(.087, .003, sides=64), at=(0, 0, .115), group="earth", material="soil")
    for row, (color, count, reach, height) in enumerate([
        ("#236651", 11, .235, .150), ("#3f9160", 9, .190, .204),
        ("#73ad51", 7, .115, .230), ("#a4be51", 4, .058, .251),
    ]):
        finish = f"row{row}"
        plant.material(finish, base_color=color, roughness=.54)
        t = np.linspace(0, 1, 32)
        for i in range(count):
            angle = i*2*np.pi/count + row*.85
            radial = np.array([np.cos(angle), np.sin(angle), 0.])
            tip = height * (1 + .09*np.sin(7*angle))
            # A family of root-to-tip guides, each bending farther as it grows.
            path = (.007 + reach*t**1.65)[:, None] * radial
            path[:, 2] = .114 + tip*t*(1.8 - (.53 + reach*3.4)*t)
            path = geom.resample_guide(path, len(t))
            width = .002 + (.032 - .002*row)*np.sin(np.pi*t)**.7
            positions, faces, uv = geom.ribbon_guide(
                path, -radial, half_width=width, twist=.43*t*np.sin(3*angle))
            plant.part(mesh(positions, faces, uv0=uv, two_sided=True),
                       group="leaves", material=finish)
    return plant
