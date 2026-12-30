"""A splayed walnut stool with a tailored, compressible seat. Metres, +Z up."""

import numpy as np
from greenware import Asset, declare, mesh, revolve

PARAMS = {
    "impression": declare.number(0.0, 0.0, 1.0, describe="Fraction of the reference dent."),
    "edits_um": [],
}

N = 44


def woven():
    # The seam belongs to the cloth, so the weave and thread travel with the UVs.
    y, x = np.mgrid[:768, :768]
    u = (x + 0.5 - 384.0) * (0.60 / 768)
    v = (y + 0.5 - 384.0) * (0.60 / 768)
    r = np.hypot(u, v)
    theta = np.arctan2(v, u)
    warp = np.cos(x * 1.21 + 0.2 * np.sin(0.11 * y))
    weft = np.sin(y * 1.41 + 0.2 * np.sin(0.08 * x))
    twill = np.sin(1.41 * y + 1.21 * abs((x % 36) - 18))
    fleck = np.random.default_rng(384).normal(0, 0.045, x.shape)
    shade = 1 + 0.072 * warp + 0.07 * weft + 0.036 * twill + fleck
    shade *= 1 - 0.23 * np.exp(-(((r - 0.177) / 0.0026) ** 2))
    stitch = np.exp(-(((r - 0.177) / 0.00084) ** 2)) * np.clip(1 + 2 * np.cos(124 * theta), 0, 1)
    color = shade[..., None] * np.array([28.0, 115.0, 119.0])
    color += (np.array([239.0, 191.0, 116.0]) - color) * stitch[..., None]
    return np.clip(color, 0, 255).astype(np.uint8)


def walnut(hoop=False):
    # Turn the grain along the bent rim or along each spindle. Periodic
    # angular harmonics leave no discontinuity at the lathe seam.
    v, u = np.mgrid[:256, :384]
    u, v = (u + 0.5) * (2 * np.pi / 384), (v + 0.5) * (2 * np.pi / 256)
    cross, along = (v, u) if hoop else (u, v)
    wave = 6 * cross + 0.78 * np.sin(2 * cross + np.cos(along)) + 0.23 * np.cos(4 * along + cross)
    shade = 1 + 0.078 * np.sin(wave) + 0.04 * np.cos(3 * wave) + 0.026 * np.cos(11 * wave)
    shade -= 0.087 * np.maximum(0, np.sin(4 * wave)) ** 8
    return np.clip(shade[..., None] * np.array([121.0, 73.0, 50.0]), 0, 255).astype(np.uint8)


def cushion(p):
    # A square grid mapped to a disc avoids a dense fan at the dent.
    axis = np.linspace(-1, 1, N + 1)
    u, v = np.meshgrid(axis, axis)
    x = (0.188 * u * np.sqrt(1 - v * v / 2)).ravel()
    y = (0.188 * v * np.sqrt(1 - u * u / 2)).ravel()
    r = np.hypot(x, y)
    z = 0.493 - 0.024 * (r / 0.188) ** 2 - 0.0019 * np.exp(-(((r - 0.177) / 0.004) ** 2))
    top = np.column_stack([x, y, z])
    cloth = [top[:, :2].copy()]
    if p.impression:
        # A displaced elliptical hollow, raised shoulders and slight lateral pull.
        dx, dy = x - 0.029, y + 0.022
        a = 0.8 * dx + 0.6 * dy
        b = 0.8 * dy - 0.6 * dx
        s = (a / 0.077) ** 2 + (b / 0.054) ** 2
        t = np.clip((0.168 - r) / 0.041, 0.0, 1.0)
        load = p.impression * t * t * (3 - 2 * t) * np.exp(-s)
        top += load[:, None] * np.column_stack([-0.076 * dx, -0.092 * dy, -0.035 + 0.015 * s])
    if p.edits_um:
        delta = np.asarray(p.edits_um, float)
        if p.impression or delta.shape != top.shape or np.abs(delta).max() > 60000:
            raise ValueError("Expected only one field of top-vertex edits in micrometres")
        top += delta * 1e-6

    grid = np.arange(len(x)).reshape(u.shape)
    a = grid[:-1, :-1].ravel()
    b = a + N + 1
    faces = [np.column_stack([a, a + 1, b]), np.column_stack([b, a + 1, b + 1])]
    edge = np.concatenate([grid[0, :-1], grid[:-1, -1], grid[-1, :0:-1], grid[:0:-1, 0]])
    radial = top[edge, :2] / 0.188
    layers = [top]
    start = len(top)
    for radius, height, uv_r in [
        (0.195, 0.465, 0.196),
        (0.201, 0.459, 0.205),
        (0.205, 0.451, 0.214),
        (0.206, 0.442, 0.223),
        (0.205, 0.430, 0.235),
        (0.203, 0.418, 0.247),
        (0.197, 0.410, 0.257),
        (0.183, 0.404, 0.272),
    ]:
        points = np.column_stack([radial * radius, np.full(len(edge), height)])
        layers.append(points)
        cloth.append(radial * uv_r)
        ring = np.arange(start, start + len(edge))
        faces.extend(
            [
                np.column_stack([edge, ring, np.roll(edge, -1)]),
                np.column_stack([ring, np.roll(ring, -1), np.roll(edge, -1)]),
            ]
        )
        edge = ring
        start += len(ring)
    layers.append(np.array([[0.0, 0.0, 0.404]]))
    cloth.append(np.array([[0.0, 0.0]]))
    faces.append(np.column_stack([edge, np.full(len(edge), start), np.roll(edge, -1)]))
    points = np.vstack(layers)
    return mesh(
        points,
        np.vstack(faces),
        uv0=0.5 + np.vstack(cloth) / 0.60,
        values={"panel": (np.arange(len(points)) < len(top)).astype(float)},
    )


def hoop(radius, height, thickness):
    theta = np.linspace(-np.pi / 2, 1.5 * np.pi, 13)
    profile = np.column_stack(
        [radius + thickness * np.cos(theta), height + thickness * np.sin(theta)]
    )
    return revolve(profile, sides=128, crease_deg=65)


def build(p):
    stool = Asset("seat")
    stool.material("twill", base_color="#FFFFFF", roughness=0.84, base_map=woven())
    stool.material("welt", base_color="#164950", roughness=0.58)
    stool.material("walnut", base_color="#FFFFFF", roughness=0.36, base_map=walnut())
    stool.material("bentwood", base_color="#FFFFFF", roughness=0.36, base_map=walnut(True))
    stool.material("bronze", base_color="#D29B55", metallic=0.72, roughness=0.3)
    stool.material("glide", base_color="#271D1B", roughness=0.72)
    stool.part(cushion(p), group="cushion", material="twill")
    stool.part(hoop(0.2058, 0.439, 0.0026), group="piping", material="welt")
    rim = [
        (0.192, 0.378),
        (0.200, 0.382),
        (0.210, 0.393),
        (0.214, 0.401),
        (0.214, 0.410),
        (0.211, 0.414),
        (0.204, 0.414),
        (0.198, 0.408),
        (0.178, 0.406),
    ]
    stool.part(revolve(rim, sides=128), group="rim", material="bentwood")
    stool.part(hoop(0.2134, 0.404, 0.0016), group="inlay", material="bronze")
    stool.part(hoop(0.181, 0.135, 0.0065), group="footrest", material="bronze")
    # Leg profiles follow the splay. Ferrules overlap the spindle by 10 mm.
    for angle in (35, 125, 215, 305):
        # Rotate the complete spindle around the vertical axis.
        t = np.radians(angle)
        where = (0.190 * np.cos(t), 0.190 * np.sin(t), 0.003)
        for group, material, profile in (
            (
                "legs",
                "walnut",
                [
                    (0.011, 0.030),
                    (0.013, 0.058),
                    (0.014, 0.124),
                    (0.016, 0.219),
                    (0.020, 0.308),
                    (0.024, 0.343),
                    (0.025, 0.353),
                    (0.023, 0.363),
                    (0.021, 0.387),
                ],
            ),
            (
                "ferrules",
                "bronze",
                [(0.0112, 0.004), (0.0126, 0.006), (0.0132, 0.036), (0.013, 0.040)],
            ),
            (
                "collars",
                "bronze",
                [(0.0241, 0.347), (0.0258, 0.348), (0.0258, 0.354), (0.024, 0.355)],
            ),
            ("feet", "glide", [(0.010, -0.0014), (0.011, 0.001), (0.011, 0.005)]),
        ):
            stool.part(
                revolve(profile, sides=28),
                group=group,
                material=material,
                at=where,
                turn=(0, -9, angle),
            )
    return stool
