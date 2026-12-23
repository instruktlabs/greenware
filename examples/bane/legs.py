"""Clothed anatomical study in frame v2. All positions are in mm."""
from __future__ import annotations

import numpy as np
from scipy.sparse import csr_matrix

from frame import DETAIL, JOINTS, SIDES, seam
from legs_anatomy import bell, hem_height, knee_rows, leg_ring, lobe, profile, ramp
from surface import Part


# Sectors along the inside bridge, then longitudinal samples for each region.
_DENSITY = dict(zip(DETAIL, [
    (16, 43, 18, 14, 110, 20, 60),
    (12, 18,  8,  7,  48, 10, 24),
    (28, 86, 40, 28, 210, 42, 115),
    ( 8, 11,  4,  4,  27,  6, 13),
    ( 4,  6,  3,  2,  16,  3,  8),
]))


def _faces(rows, columns, *, wrap=True):
    """Upper to lower, with angular columns from anterior toward lateral."""
    grid = np.arange(rows*columns, dtype=np.int32).reshape(rows, columns)
    if wrap:
        grid = np.column_stack([grid, grid[:, 0]])
    a, b = grid[:-1, :-1], grid[1:, :-1]
    c, d = grid[:-1, 1:], grid[1:, 1:]
    return np.stack([a, b, c, c, b, d], axis=-1).reshape(-1, 3)


def _tube(rings):
    return rings.reshape(-1, 3), _faces(*rings.shape[:2])


def _toe(rings, toe, point):
    """Thin the rings as they close around the end of the sock.

    Keeping full ankle density all the way to the tip produces slivers
    that pinch in a toe bend. The shared angular positions stay ordered.
    """
    base, surface = _tube(rings)
    vertices, faces = [base], [surface]
    index = len(base)
    n = rings.shape[1]
    prev = np.arange(n)+index-n
    old = np.arange(n)
    for ring in toe:
        span = np.linalg.norm(ring-np.roll(ring, 1, axis=0), axis=1).sum()
        target = np.clip(round(span*n/235.), 6, n)
        keep = np.round(np.arange(target)*n/target).astype(int)
        next_ring = np.arange(target)+index
        vertices.append(ring[keep])
        k = l = 0
        tris = []
        while k < len(prev) or l < target:
            a = prev[k%len(prev)]
            b = next_ring[l%target]
            if l == target or (k < len(prev) and old[k] < keep[l]):
                k += 1
                tris.append([a, b, prev[k%len(prev)]])
            else:
                l += 1
                tris.append([a, b, next_ring[l%target]])
        faces.append(np.asarray(tris))
        index += target
        old, prev = keep, next_ring
    faces.append(np.stack([prev, np.full_like(prev, index), np.roll(prev, -1)], axis=1))
    return np.vstack([*vertices, point]), np.vstack(faces).astype(np.int32)


def _orient(v, f, sign):
    return v * [sign, 1., 1.], f if sign > 0 else f[:, ::-1]


def _join(pieces):
    vertices, faces, index = [], [], 0
    for v, f in pieces:
        vertices.append(v)
        faces.append(f+index)
        index += len(v)
    v, order = np.unique(np.vstack(vertices), axis=0, return_inverse=True)
    return v, order[np.vstack(faces)].astype(np.int32)


def _fair_bridge(v, f, detail):
    """Spread the local change of curvature at both ends of the gusset.

    This operates on the sewn surface so both sides have the same tangent.
    The waist, outer thighs and turned hems stay fixed.
    """
    x, y, z = v.T
    strength = (ramp(z, 768, 840)*ramp(z, 961, 883)*ramp(np.abs(x), 147, 47)
                *(.75+.25*bell(z, 856, 11)))
    i, j = f[:, [0, 1, 2]].ravel(), f[:, [1, 2, 0]].ravel()
    neighbor = csr_matrix((np.ones(len(i)), (i, j)), (len(v), len(v)))
    scale = 1./np.maximum(1., np.asarray(neighbor.sum(axis=1)))
    value = v
    for _ in range((8, 4, 20, 2, 1)[DETAIL.index(detail)]):
        local = (neighbor@value)*scale
        value = value + (.48*strength)[:, None]*(local-value)
    return value, f


def _pelvis(waist, z, side):
    """Half of the continuous shorts. Both center edges are shared."""
    u = np.linspace(0, 1, len(waist))
    a = np.pi*u
    # The medial ends approach the bridge as the two thigh contours form.
    # The high section exactly continues both the positions and the
    # derivatives of the torso seam before the edge of the waistband.
    x_radius, cy, depth, fullness = np.moveaxis(_HIP(z), -1, 0)
    x = x_radius*np.sin(a)
    y = cy-depth*np.cos(a)
    b = (1.5*u-.25)*np.pi
    dx = 104.5*(1+np.sin(b))-104.5*(1-np.sqrt(.5))*(bell(u, 0, .091)+bell(u, 1, .091))
    dy = -54-111*np.cos(b) + 6*bell(u, 0, .10) - 4*bell(u, 1, .10)
    x = x*(1-fullness)+dx*fullness
    y = y*(1-fullness)+dy*fullness
    # Soft gluteal mass pressing into the back panel, slight hip hollow,
    # and only broad changes on the front of the opaque fabric.
    y += 23*bell(z, 940, 55)*bell(x, 85, 61)*ramp(a, 1.3, 2.7)
    y -= 8*bell(z, 938, 62)*bell(x, 0, 27)*ramp(a, 1.5, 2.1)
    y -= 6*bell(z, 937, 75)*bell(x, 115, 48)*ramp(a, 1.4, .15)
    x -= 3.*bell(z, 957, 25)*bell(a, 1.88, .45)
    x += (1.4+side*.35)*bell(z, 1009, 19)*bell(a, 1.61, .38)
    # Tension drawn from the side seam, two fine ridges around the elastic.
    pressure = (2.6*bell(z, 1075, 11) + 1.6*bell(z, 1058, 2.7)
                + 1.1*bell(z, 1089, 2.5) - 1.4*bell(z, 1051, 3.))
    tension = 924+45*(a-.8)+side*4+14*(a-.65)**2
    front = (1.85*bell(z, tension, 7.)-1.22*bell(z, tension+9, 6.))*bell(a, .83, .29)
    front += 1.05*bell(z, tension+22-17*a+8*side, 6.)*bell(a, .63, .24)
    front -= 1.1*bell(z, 889+11*a+side*6, 7.)*bell(a, .55, .27)
    pressure = pressure + front*ramp(np.sin(a), .01, .3)
    pressure += 2.7*bell(z, 898-26*(a-2.4), 8.)*bell(a, 2.56, .37)
    pressure -= 1.7*bell(z, 889-27*(a-2.4), 9.)*bell(a, 2.42, .30)
    x += pressure*np.sin(a)
    y -= pressure*np.cos(a)
    x[:, (0, -1)] = 0.
    # Body taper at the attachment remains exactly as in frame.seam.
    rest = np.stack([(163-.1*(z-1100))*np.sin(a),
                     -56+.025*(z-1100)-(127-.025*(z-1100))*np.cos(a),
                     np.broadcast_to(z, x.shape)], axis=-1)
    rest[:, (0, -1), 0] = 0.
    t = ramp(z, 1097, 1087)[..., None]
    v = rest + t*(np.stack([x, y, np.broadcast_to(z, x.shape)], axis=-1)-rest)
    v[0] = waist
    return v


#          z       width / 2, center y, half depth, degree of separation
_HIP = profile([
    (856,          209,       -54,     125,      1.00),
    (880,          207,       -51,     136,       .81),
    (914,          204,       -46,     138,       .48),
    (948,          200,       -44,     134,       .22),
    (982,          191,       -46,     132,       .07),
    (1026,         177,       -51,     130,       .00),
    (1060,         168,       -55,     128,       .00),
    (1100,         163,       -56,     127,       .00),
])


def _shorts(waist, a, sign, density, skin_edge):
    from legs_uv import yoke_and_legs
    from legs_flow import hip_grid
    bridge, hip, gather, thigh, *_ = density
    z = hip_grid(np.linspace(0.,1.,len(waist)),hip,1100.,856.)
    yoke = _pelvis(waist, z, sign)
    # The inside bridge uses the very same vertices on the two sides.
    # Two full closed tubes below it, one continuous loop above.
    b = np.linspace(yoke[-1, -1], yoke[-1, 0], bridge+1)[1:-1]
    split = np.vstack([yoke[-1], b])
    # Flatten the bridge tangents across the inseam, then transition to
    # round thigh sections before the shorts end.
    tuck = ramp(-np.sin(a), .43, .97)
    t = np.linspace(0., 1., gather+1)[:, None]
    z = 856 - 82*t*(1.-tuck*(1.-t))
    start = leg_ring(856., a, sign, 3.)
    rows = leg_ring(z, a, sign, 3.)
    residual = split-start
    rows += residual*(1.-t[..., None])**(1.58+1.75*tuck[..., None])
    rows[0] = split
    # Seam allowance turns under against the skin. A separate strip is
    # unnecessary, so the same closed boundary survives every resolution.
    t = np.linspace(0., 1., thigh+1)[1:, None]
    hem = hem_height(a, sign)
    z = hem+(774.-hem)*(1.-t)**1.52
    above = z-hem
    thickness = (3.+1.7*bell(above, 3., 2.7)-.58*bell(above, 10., 1.9)
                 +.87*bell(above, 13., 2.)+1.4*bell(above, 32.-9*np.sin(a), 5.)*lobe(a,.8,.53))
    thickness -= 6.*bell(above, 0., .78)
    lower = leg_ring(z, a, sign, thickness)
    lower[-1] = skin_edge
    tube = np.concatenate([rows, lower])
    pieces = [_orient(yoke.reshape(-1, 3), _faces(*yoke.shape[:2], wrap=False), sign),
              _orient(*_tube(tube), sign)]
    return pieces,yoke_and_legs(yoke,tube,sign)


# Sections carry a loop around the heel and turn forward toward the toes.
# Top travels down the instep while the rear rolls under onto the sole.
#       step     x offset, radius,  top y, z,   back/sole y, z
_FOOT = profile([
    (0,             0,       33,    -44, 126,         42,   126),
    (1,             0,       34,    -49, 119,         47,   110),
    (2,             0,       35,    -56, 114,         53,    93),
    (3,             0,       36,    -64, 110,         58,    77),
    (4,             0,       37,    -72, 107,         60,    63),
    (5,             0,       38,    -81, 103,         58,    50),
    (6,             1,       38,    -91,  98,         49,    41),
    (7,             2,       38,   -102,  94,         29,    36),
    (8,             3,       39,   -114,  89,          6,    35),
    (9,             4,       41,   -127,  85,        -21,    35),
    (10,            4,       44,   -141,  81,        -54,    35),
    (11,            4,       48,   -155,  78,        -88,    34),
    (12,            3,       51,   -168,  74,       -119,    33),
    (13,            1,       52,   -177,  71,       -145,    32),
    (14,           -1,       51,   -185,  70,       -166,    32),
    (15,           -3,       49,   -193,  70,       -181,    32),
    (16,           -6,       46,   -201,  69,       -193,    33),
    (17,          -11,       39,   -208,  66,       -203,    35),
    (18,          -16,       29,   -214,  60,       -211,    39),
    (19,          -20,       16,   -217,  55,       -216,    44),
    (20,          -21,        0,   -218,  50,       -218,    50),
])


def _sock(a, sign, density, skin_edge):
    cuff, foot = density[-2:]
    t = np.linspace(0., 1., cuff+1)[:, None]
    z = 222.-96*t**1.28
    rib = (1.95+1.2*bell(z, 218, 2.8)-.68*bell(z, 206, 1.95)
           + .65*bell(z, 201, 2.1)+.94*bell(z, 163.+6.*np.sin(a), 2.4)
           + 1.35*bell(z, 145.+8.*np.sin(a)+sign*3., 3.1)*lobe(a, .24, .83)
           - .98*bell(z, 138.+8.*np.sin(a)+sign*3., 3.0)*lobe(a, .31, .74))
    ankle = leg_ring(z, a, sign, rib)
    ankle[0] = skin_edge
    t = np.linspace(0., 20., foot+1)[:, None]
    cx, rx, fy, fz, hy, hz = np.moveaxis(_FOOT(t), -1, 0)
    sn, cs = np.sin(a), np.cos(a)
    x = cx + rx*sn
    y = (fy+hy)*.5 + (fy-hy)*.5*cs
    z = (fz+hz)*.5 + (fz-hz)*.5*cs
    # Distinct ankle landmarks, the medial arch and lateral border, and
    # oblique outer toes under a single opaque sock.
    x += (5.8*bell(t, 1.5, .94)*lobe(a, 1.72, .36)
          - 3.5*bell(t, .36, .82)*lobe(a, -1.40, .33))
    x += 7.6*bell(y, -56, 35)*lobe(a, -1.73, .59)*ramp(t, 2, 7)
    outer = ramp(x, -15., 48.)
    y += 24.*outer*ramp(t, 11, 17)
    arch = ramp(t, 5, 8)*bell(y, -63, 34)
    z += arch*(3.9+16.*ramp(x, 26, -29))*ramp(cs, 1., -1.)
    z += 5.3*bell(t, 6., 3.2)*lobe(a, -.50, .45)
    z -= 5.5*bell(t, 8.2, 3.)*lobe(a, .84, .48)
    z += (1.75*bell(t, 2.4+1.15*sn, .42)-1.2*bell(t, 1.7+1.12*sn, .38))*lobe(a, -.15, .70)
    z += 1.1*bell(t, 15.3-1.9*sn, .36)*ramp(cs, -.16, .88)
    z -= 4.4*ramp(t, 10, 16)*outer*ramp(cs, -.35, .87)
    z += 2.4*bell(t, 16, 1.45)*lobe(a, -.43, .36)*ramp(t, 20, 17)
    # Toe direction comes from the ankle to the shared toe pivot.
    px, py, _ = JOINTS['left_foot']
    tx, ty, _ = JOINTS['left_toes']
    angle = np.arctan2(tx-px, py-ty)
    arc = np.stack([px+x*np.cos(angle)-y*np.sin(angle),
                    py+y*np.cos(angle)+x*np.sin(angle), z], -1)
    arc += (ankle[-1]-arc[0])*(1.-ramp(t, 0, 3.8))[..., None]
    start = int(np.ceil(foot*.80))
    return _toe(np.concatenate([ankle, arc[1:start]]), arc[start:-1], arc[-1].mean(axis=0))


def anatomy(detail='study') -> list[Part]:
    """Five stable parts, with one open waist loop after exact welding."""
    from legs_uv import calf, chart, planar
    waist = seam('waist', detail)
    half = len(waist)//2
    density = _DENSITY[detail]
    columns = half + density[0]
    a = np.pi*.5 + (np.arange(columns)-half*.5)*2*np.pi/columns
    pieces, shorts, charts = [], [], []
    for side, sign in SIDES.items():
        sampling = np.linspace(0., 1., density[4]+1)[:, None]
        rings = knee_rows(sampling, a, sign)
        waist_side = waist[sign*np.arange(half+1)] * [sign, 1., 1.]
        cut,uv = _shorts(waist_side, a, sign, density, rings[0])
        shorts.extend(cut)
        charts.extend(uv)
        skin=Part('legs_'+side, 'legs', 'skin', *_orient(*_tube(rings), sign))
        pieces.append(calf(skin,rings,a,sign))
        feet = _sock(a, sign, density, rings[-1])
        pieces.append(planar(Part('legs_'+side+'_sock', 'socks', 'lining', *_orient(*feet, sign))))
    yoke = _fair_bridge(*_join(shorts), detail)
    compression=Part('legs_shorts', 'shorts', 'compression', *yoke)
    from legs_flow import redirect
    return redirect([chart(compression,np.vstack(charts)), *pieces])


def costume(detail='study') -> list[Part]:
    """Outer layers only, aligned with the covered anatomy."""
    from legs_fabric import shell
    from legs_panels import panels
    from legs_boot import boots
    from legs_finish import dress
    from legs_flow import redirect
    body=redirect([shell(detail)])[0]
    return dress([body,*redirect(panels(detail,body)),*boots(detail)])
