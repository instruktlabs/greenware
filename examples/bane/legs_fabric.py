"""The trouser pattern. The same material coordinates drive the detail panels.

The upper half of each side wraps from the fly at u=0 to the seat at u=1.
Below the rise, a=0 faces front and a=pi/2 is the side seam. Calf panels
stay in these coordinates while the cloth bunches under their edges.
"""
from __future__ import annotations

import numpy as np

from frame import DETAIL, JOINTS, SIDES
from legs import _faces, _fair_bridge, _join, _orient, _tube
from legs_anatomy import bell, lobe, profile, ramp
from surface import Part


SPLIT = 820.
TOP = 1074.
HEM = 251.
PI = np.pi
HALF = PI*.5
_DENSITY = dict(zip(DETAIL, [
    (104, 64, 155),
    ( 64, 45,  79),
    (168,115, 284),
    ( 40, 20,  51),
    ( 24, 17,  30),
]))


def _stack(x, y, z):
    return np.stack(np.broadcast_arrays(x, y, z), -1)


def _dart(z, centre, width, strength):
    """The broad face of a fold and a smaller hollow along its upper edge."""
    return strength*(.74*bell(z, centre, width*1.19) - .77*bell(z, centre+1.31*width, .62*width))


def _rise(u, z, sign):
    """Half pelvis, signed only at tessellation. Front and back meet exactly."""
    u, z = np.broadcast_arrays(u, z)
    upper_x, cy, ry, share = np.moveaxis(_TOP_FIT(z), -1, 0)
    arc = u*PI
    b = (1.5*u-.25)*PI
    off = 114.*(1-np.sqrt(.5))
    split_x = (114.*(1.+np.sin(b))-off*(bell(u, 0, .086)+bell(u, 1, .086))
               -3.2*bell(u,.5,.185))
    split_y = -54.-132.*np.cos(b) + 12.*bell(u, 0, .10) - 5.*bell(u, 1, .09)
    x = (1.-share)*upper_x*np.sin(arc)+share*split_x
    y = (1.-share)*(cy-ry*np.cos(arc))+share*split_y
    y += 18.*bell(x, 99, 70)*bell(z, 947, 63)*ramp(arc, 1.52, 2.74)
    y -= 7.*bell(x, 0, 38)*bell(z, 909, 76)*ramp(arc, 1.8, 2.4)
    y -= 12.*bell(x, 132, 83)*bell(z, 946, 60)*ramp(arc, 1.44, .16)
    # Bias-cut tension into the fly. The short creases do not mirror.
    # Two diagonal fans cross the front of the yoke. Each starts with a
    # narrow tuck at the fly and disappears into the pocket opening.
    sidepull=sign*(3.6-.042*x)
    front = (_dart(z, 923.+.38*x+sidepull-.00065*(x-91.)**2, 10.2, 8.5)*bell(x, 73, 66)
             + _dart(z, 902.+.19*x-sign*4, 8.3, 7.8)*bell(x, 68, 54)
             + _dart(z, 882.+.43*x+sign*8, 11.4, 5.1)*bell(x, 142, 59)
             + _dart(z, 958.+.25*x+sign*7, 8.7, 6.2)*bell(x, 63, 49)
             + _dart(z, 986.+.13*x-sign*5, 7.6, 4.4)*bell(x, 101, 52)
             - 4.6*bell(x, 29.+.32*(875.-z), 9.)*bell(z, 868, 32)
             + 3.2*bell(x, 45.+.43*(878.-z), 12.)*bell(z, 869, 37)
             - 1.8*bell(x, 81.+.55*(967.-z), 13.)*bell(z, 962, 18)
             + _dart(z, 861.+.32*x+sign*6., 10.8, 5.9)*bell(x, 64., 40.))
    # Height changes across the welt, then the short turns into the side seam.
    front+=(_dart(z,916.+.27*x+13.*sign,8.8,5.7)*bell(x,178.,25.)
            -3.2*bell(z,978.-.39*(x-188.),6.)*bell(x,179.,21.)
            +4.2*bell(z,950.+.56*(x-175.),8.)*bell(x,183.,15.))
    # Local tension under two loop stitches. The lower web keeps the
    # waistband compressed, while the fabric below can flare out.
    front += (2.9*bell(x,123.+.53*(z-1006.),9.)
              -2.3*bell(x,135.+.41*(z-1007.),8.))*bell(z,1006.,15.)
    back = (_dart(z, 882.-.22*x+sign*6, 13., 5.5)*bell(x, 111, 59)
            + _dart(z, 847.+.20*x-sign*5, 8., 4.2)*bell(x, 74, 57)
            - 3.7*bell(z, 904.+.44*x, 10.)*bell(x, 79, 33))
    sideline = 2.2*bell(arc, 1.57+.0006*(980-z), .027)
    pressure = ((front*ramp(arc, 1.67, .81)+back*ramp(arc, 1.56, 2.31))*ramp(x, 4, 25)
                +sideline)*ramp(z, 1050, 1021)
    pressure += (.9*bell(z, 1027., 2.5)-1.2*bell(z, 1038., 4.2))
    x += pressure*np.sin(arc)
    y -= pressure*np.cos(arc)
    x = np.where((u == 0.)|(u == 1.), 0., x)
    return _stack(x, y, z)


# z, half width, depth centre, front-to-back radius, pull into two thighs
_TOP_FIT = profile([
    (820,    228,  -54,  139,  1.0),
    (847,    223,  -48,  144,   .76),
    (883,    219,  -42,  149,   .43),
    (915,    217,  -39,  148,   .20),
    (951,    214,  -40,  145,   .08),
    (988,    206,  -43,  142,   .00),
    (1010,   199,  -48,  141,   .00),
    (1027,   193,  -52,  142,   .00),
    (1043,   188,  -55,  142,   .00),
    (1051,   182,  -56,  138,   .00),
    (1059,   175,  -56,  134,   .00),
    (1065,   174,  -56,  134,   .00),
    (1074,   174,  -56,  134,   .00),
])


# z, lateral centre, sagittal centre, width radius, anterior and posterior radii
_LEG_FIT = profile([
    (251,   179,    0,   67,  75,  73),
    (257,   181,    0,   75,  78,  79),
    (268,   180,   -2,   77,  84,  83),
    (284,   179,   -4,   76,  83,  85),
    (311,   177,   -8,   74,  79,  86),
    (338,   175,  -13,   78,  79,  90),
    (377,   173,  -18,   81,  83,  95),
    (407,   171,  -23,   81,  84,  94),
    (440,   168,  -32,   79,  85,  92),
    (473,   165,  -39,   75,  87,  91),
    (506,   162,  -48,   76,  88,  91),
    (542,   158,  -54,   79,  89,  96),
    (573,   154,  -56,   82,  92,  99),
    (608,   149,  -57,   87,  99, 102),
    (643,   143,  -57,   92, 104, 108),
    (683,   136,  -58,   97, 109, 114),
    (725,   129,  -58,  103, 115, 121),
    (766,   122,  -57,  109, 122, 126),
    (796,   118,  -56,  111, 128, 130),
    (820,   114,  -54,  111, 132, 132),
])


def _drape(a, z, sign):
    """Gravity from the seat, compressed popliteal folds, tibia and boot cuffs."""
    s, c = np.sin(a), np.cos(a)
    front = lobe(a, .04, .68)
    outer = lobe(a, 1.50, .68)
    back = lobe(a, PI, .77)
    inner = lobe(a, -1.5, .79)
    # Upper leg. Front tension travels away from the inside of the crotch.
    q = (front*(_dart(z, 785.+17*s+12*s*s+4*sign, 9., 4.9)
                + _dart(z, 747.+31*s+sign*9, 14., 4.6)
                + _dart(z, 695.-26*s+8*sign, 11., 2.7)*lobe(a,-.26,.38))
         + back*(_dart(z, 801.-40*s+sign*5, 11., 6.6)
                 + _dart(z, 770.-13*s+12*s*s, 13., 4.8)
                 + _dart(z, 720.+45*s+sign*13, 16., 4.8)*lobe(a, 2.57, .38))
         + inner*(_dart(z, 755.+42*c-sign*9, 12., 3.4)
                  + _dart(z, 702.-37*c+sign*8, 11., 4.1)))
    # One long valley under the cargo box and the soft corner folds.
    q += (-3.3*bell(z, 698, 66)*lobe(a, -.24-.002*(z-700), .10)
          + 3.5*bell(z, 736, 61)*lobe(a, -.55-.002*(z-700), .15)
          + 4.9*bell(z, 721, 71)*lobe(a, 2.38-.0011*(z-700), .14)
          - 3.3*bell(z, 731, 75)*lobe(a, 2.49-.0019*(z-700), .10))
    # Draw toward the inner corner of the loaded cargo pocket.
    q += (_dart(z,727.-43.*s+8.*sign,10.,5.7)*lobe(a,-.41,.31)
          +_dart(z,674.-34.*s+3.*sign,8.7,4.6)*lobe(a,-.22,.45)
          -3.1*bell(z,682.,37.)*lobe(a,-.104+.0023*(z-710.),.079))
    # The folds fan away from the more rigid panel around the kneecap.
    q += (front*(_dart(z, 646.+19*s-24*s*s+4*sign, 11., 6.1)
                 + _dart(z, 621.+8*s-18*s*s, 8., 4.8)*lobe(a,.36,.53)
                 + _dart(z, 660.-22*s-sign*6, 8., 4.7)*lobe(a,-.58,.35))
          + outer*(_dart(z, 602.+35*c+sign*5, 12., 6.4)
                   + _dart(z, 552.-21*c+4*sign, 9., 4.5)
                   + _dart(z, 513.+36*c-sign*4, 13., 5.0))
          + inner*(_dart(z, 590.-33*c+6*sign, 13., 5.9)
                   + _dart(z, 550.+42*c, 9., 5.6)
                   + _dart(z, 522.+17*c-sign*4, 12., 4.2))
          + back*(_dart(z, 617.+38*s-sign*7, 13., 6.3)*lobe(a,3.72,.63)
                  + _dart(z, 576.-17*s-sign*5, 10., 7.4)*lobe(a,2.68,.46)
                  + _dart(z, 542.+9*s-11*s*s, 10., 5.5)
                  + _dart(z, 507.+27*s+5*sign, 14., 5.8)*lobe(a,2.97,.52)))
    # An asymmetric spiral of compression above the boot, then the cuff
    # with short standing flutes where the wide cloth gathers in.
    q += (front*(_dart(z, 437.+42*s, 12., 3.)
                 + _dart(z, 381.+26*s+6*sign, 11., 4.2)
                 + _dart(z, 349.+11*s+14*s*s+8*sign, 11., 10.3)
                 + _dart(z, 303.-20*s+16*s*s-4*sign, 9., 13.6)*lobe(a,.37,.58)
                 + _dart(z, 276.+23*s-5*sign, 8., 8.2)*lobe(a,-.38,.54)
                 + _dart(z, 288.-34*s+8*sign, 7., 6.6)*lobe(a,.42,.45))
          + outer*(_dart(z, 406.-18*c-7*sign, 18., 6.3)
                   + _dart(z, 365.-31*c-4*sign, 11., 5.8)
                   + _dart(z, 315.+21*c+8*sign, 12., 6.7)*lobe(a,1.87,.68)
                   + _dart(z, 279.+9*c-4*sign, 9., 4.1))
          + inner*(_dart(z, 405.+27*c, 14., 5.7)
                   + _dart(z, 333.+32*c-sign*8, 14., 7.1)
                   + _dart(z, 289.-31*c+sign*3, 11., 5.5))
          + back*(_dart(z, 468.-23*s+sign*8, 12., 3.6)
                  + _dart(z, 417.+15*s-sign*7, 17., 5.8)
                  + _dart(z, 361.+28*s+sign*9, 13., 8.1)
                  + _dart(z, 322.-23*s+8*s*s-3*sign, 13., 8.4)*lobe(a,3.44,.55)
                  + _dart(z, 282.-10*s+sign*5, 10., 6.6)))
    q += (-5.2*lobe(a, .62 + .004*(z-287), .13)
          + 4.5*lobe(a, 1.01-.003*(z-287), .18)
          - 4.4*lobe(a, -1.3-.001*(z-280), .14)
          - 3.5*lobe(a, 2.12+.001*(z-296), .13)
          + 2.7*lobe(a, 2.85-.002*(z-323), .17))*bell(z, 288, 33)
    q += 1.7*lobe(a, 1.57+.04*np.sin(z*.023), .042)
    q *= 1.-.64*ramp(z, 404, 490)*ramp(z, 607, 583)*lobe(a, .12, .63)
    q *= 1.-.62*ramp(z, 680, 720)*ramp(z, 820, 785)*lobe(a, 1.0, 1.1)
    return q*ramp(z, 251, 261)*ramp(z, 820, 797)


def _leg(a, z, sign):
    a, z = np.broadcast_arrays(a, z)
    cx, cy, rx, front, rear = np.moveaxis(_LEG_FIT(z), -1, 0)
    kx, ky, kz = JOINTS['left_lower_leg']
    sweep = ramp(z, HEM, kz)*ramp(z, SPLIT, kz)
    cx, cy = cx+(kx-157)*sweep, cy+(ky+54)*sweep
    sn, cs = np.sin(a), np.cos(a)
    q = _drape(a, z, sign)
    x = cx+sn*(rx+q)
    y = cy-cs*((front+rear)*.5+.5*cs*(front-rear)+q)
    # Trousers turn slightly out with the feet.
    yaw = (.131*bell(z, 529, 214)+.024)*ramp(z, SPLIT, 720)
    X = cx+(x-cx)*np.cos(yaw)-(y-cy)*np.sin(yaw)
    Y = cy+(y-cy)*np.cos(yaw)+(x-cx)*np.sin(yaw)
    Z = z+(4.2*sn-3.5*cs+1.9*sign*np.sin(3*a+.5))*ramp(z, 341, 253)
    return _stack(X,Y,Z)


def leg(a, z, sign):
    """Panel coordinates over the rise and legs, before mirroring."""
    a, z = np.broadcast_arrays(a, z)
    u = (a+PI*.25)/(1.5*PI)
    p = _leg(a, np.minimum(z, SPLIT), sign)
    if np.any(z > 740):
        top = _rise(np.clip(u, 0., 1.), np.maximum(z, SPLIT), sign)
        mix = (1-ramp(z, SPLIT, 740))[..., None]
        # Inside the split an interpolated bridge replaces the tucked arc.
        if np.any(u > 1):
            t = np.clip((u-1)*3., 0., 1.)[..., None]
            b = (1.-t)*_rise(1., SPLIT, sign)+t*_rise(0., SPLIT, sign)
            top = np.where((u > 1.)[..., None], b, top)
        ref = _leg(a, SPLIT, sign)
        p = np.where((z >= SPLIT)[..., None], top, p+mix*(top-ref))
    return p


def shell(detail):
    """Sew a single continuous piece with turned edges at the waist and cuffs."""
    from legs_uv import chart, yoke_and_legs
    n, upper, lower = _DENSITY[detail]
    h = n*3//4
    u = np.linspace(0., 1., h+1)
    a = (np.arange(n)*2./n-.25)*PI
    pieces,charts = [],[]
    from legs_flow import hip_grid, knee_grid
    for sign in SIDES.values():
        grid_z=hip_grid(u,upper,TOP,SPLIT)
        # Spend a few more columns where the bias folds turn into the
        # placket. Leave both sewn rings and the back half unchanged.
        spread=ramp(grid_z,SPLIT,876.)*ramp(grid_z,TOP,1018.)
        grid_u=u-.026*spread*np.sin(PI*4.*u)*ramp(u,.45,.18)
        top = _rise(grid_u,grid_z,sign)
        lower_z, redirected = knee_grid(a,lower,sign,SPLIT,HEM)
        tube = leg(redirected, lower_z, sign)
        tube[0, :h+1] = top[-1]
        tube[0, h+1:] = np.linspace(top[-1,-1], top[-1,0], n-h+1)[1:-1]
        # Turned-in waist facing and compressed boot opening.
        roll = _stack(np.sin(u*PI), -np.cos(u*PI), 0.)
        roll[[0, -1], 0] = 0.
        top = np.concatenate([(top[0]-3.*roll-[0.,0.,5.])[None],
                              (top[0]-2.*roll+[0.,0.,.6])[None], top])
        direction = _stack(np.sin(a), -np.cos(a), 0.)
        foot = tube[-1]
        tube = np.concatenate([tube, (foot-3.1*direction-[0,0,1.])[None],
                               (foot-5.8*direction+[0.,0.,1.2])[None]])
        pieces.append(_orient(top.reshape(-1, 3), _faces(*top.shape[:2], wrap=False), sign))
        pieces.append(_orient(*_tube(tube), sign))
        charts.extend(yoke_and_legs(top,tube,sign))
    v, f = _fair_bridge(*_join(pieces), detail)
    return chart(Part('legs_trousers', 'trousers', 'trousers', v, f),np.vstack(charts))
