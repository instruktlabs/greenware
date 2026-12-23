"""The leg's long curves and its changing cross sections in rest pose, mm.

One angular coordinate per side. Zero is forward, pi/2 is lateral.
The frame owns the joints. Tables give the outside of the core before
the separate muscle bellies, bony landmarks and cloth compression.
"""
import numpy as np
from scipy.interpolate import CubicSpline

from frame import JOINTS


def ramp(x, start, stop):
    t = np.clip((x-start)/(stop-start), 0., 1.)
    return t*t*(3.-2.*t)


def bell(x, center, sigma):
    return np.exp(-.5*((x-center)/sigma)**2)


def lobe(a, angle, spread):
    return np.exp((np.cos(a-angle)-1.)/spread**2)


def profile(rows):
    table = np.array(rows, dtype=float)
    return CubicSpline(table[:, 0], table[:, 1:], bc_type='natural')


# Heights measured along Z. Deliberately staggered peaks of width and depth.
#         z     cx,    cy,   half width, forward, posterior, external rotation
_SHAFT = profile([
    (126,       183,     0,     33,      44,       42,      8),
    (147,       182,    -1,     31,      42,       39,      8),
    (171,       181,    -2,     31,      41,       40,      8),
    (204,       180,    -4,     34,      41,       44,      8),
    (240,       179,    -7,     38,      43,       49,      8),
    (272,       177,   -10,     43,      44,       55,      8),
    (310,       175,   -14,     50,      45,       62,      8),
    (354,       173,   -19,     58,      49,       68,      8),
    (396,       171,   -24,     62,      52,       70,      8),
    (434,       169,   -31,     60,      54,       66,      8),
    (468,       166,   -39,     56,      55,       61,      8),
    (497,       163,   -47,     52,      56,       59,      8),
    (517,       161,   -51,     51,      56,       57,      8),
    (536,       159,   -53,     51,      55,       58,      8),
    (553,       157,   -54,     52,      55,       60,      8),
    (575,       154,   -55,     54,      57,       65,      8),
    (598,       151,   -56,     58,      61,       71,      8),
    (622,       148,   -57,     63,      68,       77,      7),
    (657,       144,   -59,     71,      76,       84,      6),
    (709,       136,   -61,     80,      85,       92,      5),
    (768,       126,   -61,     87,      93,      101,      4),
    (821,       117,   -56,     93,     100,      111,      3),
    (866,       110,   -51,     96,     106,      118,      2),
])


def leg_ring(z, a, sign, cloth=0.):
    """Sample the right or left leg as a continuous periodic field.

    Axial arrays use a final length-1 dimension. The angle can be either
    one turn or a two-dimensional field for changing sampling directions.
    The result uses positive lateral X until final mirroring.
    """
    z = np.asarray(z, float)
    a = np.asarray(a, float)
    cx, cy, rx, forward, rear, turn = np.moveaxis(_SHAFT(z), -1, 0)
    kx, ky, kz = JOINTS['left_lower_leg']
    follow = ramp(z, 126, kz)*ramp(z, 856, kz)
    cx = cx+(kx-157)*follow
    cy = cy+(ky+54)*follow
    sn, cs = np.sin(a), np.cos(a)

    def mass(level, length, angle, width):
        return bell(z, level, length)*lobe(a, angle, width)

    # Proximal thigh. A strong but relaxed quadriceps, oblique adductor
    # plane, IT band, split posterior tendons and shallow central hollow.
    thigh = (
        9.7*mass(730, 88, .08+(z-720)*.0010, .35)
        + 10.6*mass(672, 71, 1.02 + (z-680)*.0027, .39)
        + 5.1*mass(757, 88, -1.72, .56)
        - 3.3*mass(655, 68, .55+(z-650)*.0017, .17)
        - 2.3*mass(705, 90, 1.77, .24)
        + 7.1*mass(691, 81, 2.63+(z-705)*.0026, .40)
        + 6.5*mass(704, 82, -2.62, .45)
        - 3.4*mass(622, 43, np.pi-.10, .36)
        + 5.2*mass(586, 42, 2.25+(z-575)*.0036, .21)
        + 5.3*mass(582, 48, -2.34-(z-578)*.0041, .22)
        + 2.5*mass(698, 98, -.89+(z-720)*.0058, .24)
        - 1.5*mass(714, 72, -.58+(z-720)*.0058, .19)
    )
    # The medial head descends farther than the outer head. The patellar
    # apex narrows toward the tibial tuberosity. Leave space at both sides.
    knee = (
        11.4*mass(612, 31, -.85-(z-599)*.0032, .38)
        + 3.1*mass(596, 19, -.61, .31)
        - 1.7*mass(591, 19, -.39, .16)
        + 4.7*mass(603, 36, .03, .24)
        + 4.9*mass(562, 20, -1.29, .33)
        + 3.7*mass(559, 19, 1.25, .33)
        + 3.2*mass(532, 10, -1.09, .29)
        + 4.3*mass(525, 11, 1.83, .25)
        - 2.4*mass(553, 19, .63, .21)
        - 2.3*mass(556, 20, -.56, .21)
        + 3.8*mass(520, 23, .02, .22)
        + 3.2*mass(495, 12, .07, .27)
        - 4.7*mass(552, 26, np.pi, .47)
        - 2.1*mass(543+7*sn, 4.3, np.pi+.14, .67)
        - .9*mass(532+5*sn, 3.5, -.04, .41)
        + 1.6*mass(536-3*sn, 10, .35, .21)
        + 1.4*mass(531+3*sn, 11, -.34, .24)
    )
    cap_width = .22+.18*ramp(z, 530, 569)
    plateau = np.exp(-.54*((2-2*np.cos(a-.025)) / cap_width**2)**1.55)
    knee += 6.1*np.exp(-.55*np.abs((z-558-4*sn)/24)**2.6)*plateau
    knee += 1.7*mass(563+5*sn, 11, .0, .56)
    # Vastly different inside/outside calf outlines. The inner head comes
    # down lower. The muscular front tapers to the dorsiflexor at the ankle.
    calf = (
        13.8*mass(379, 52, -2.47-(z-373)*.0037, .51)
        + 11.2*mass(419, 41, 2.54+(z-390)*.0036, .45)
        + 4.1*mass(384, 55, -1.63, .43)
        - 3.8*mass(426, 48, np.pi+.05, .24)
        - 3.6*mass(317, 53, -2.14, .24)
        + 5.8*mass(331, 74, 2.03, .37)
        + 7.8*mass(393, 83, .66+(z-370)*.0025, .38)
        + 4.8*mass(378, 71, 1.38, .30)
        - 2.5*mass(354, 81, 1.11, .16)
        - 2.2*mass(365, 89, -.55, .31)
        + 3.6*mass(337, 99, -.08+(z-354)*.0013, .16)
        + 2.5*mass(207, 56, -.17, .18)
    )
    # Narrow tendon, concavities behind the malleoli and raised sock cuff.
    ankle = (
        4.1*mass(201, 54, np.pi, .25)
        - 4.6*mass(166, 40, 2.51, .27)
        - 4.3*mass(169, 43, -2.54, .26)
        + 4.4*mass(125, 15, -1.40, .27)
        + 2.6*mass(112, 17, 1.71, .31)
        + 1.1*mass(172, 37, .23, .12)
    )
    variation = sign*(.67*mass(383, 67, -1.6, 1.) - .89*mass(673, 81, .8, .9))
    radius = thigh + knee + calf + ankle + variation + cloth
    # Complex volumes stay on one connected mesh. A flatter medial tibial
    # plane and a little flattening at the sides of the patella break the oval.
    x = (rx+radius)*sn
    y = -(.5*(forward+rear)+(forward-rear)*.5*cs+radius)*cs
    y += -3.2*mass(549, 31, 0., .8)*sn**2
    az = np.deg2rad(turn)
    return np.stack([cx+x*np.cos(az)-y*np.sin(az),
                     cy+y*np.cos(az)+x*np.sin(az), np.broadcast_to(z, x.shape)], axis=-1)


def hem_height(a, sign):
    return 718 + 6*np.sin(a) - 3*np.cos(a) + sign*1.4*np.cos(2*a-.44)


def knee_rows(s, a, sign):
    # Tilt the knee loops toward the joint line as they approach the bend.
    z = _FLOW(s)
    z = z + (hem_height(a, sign)-718.)*ramp(z, 641, 718)
    # Direct rows upward around the patella and inward under the condyles.
    # The rear V leaves one loop at the fold, flanked by compression bands.
    z += bell(z, 553, 57)*(5.2*np.sin(a)+6.8*np.cos(a)+2.8*np.cos(2*a))
    z += bell(z, 565, 74)*lobe(a,np.pi,.63)*(-5.5*np.cos(3*a)+.8*sign)
    press = -1.65*bell(z, hem_height(a, sign), 5.) - .95*bell(z, 222, 5.)
    return leg_ring(z, a, sign, press)


_FLOW = CubicSpline([0, .20, .31, .41, .53, .73, 1],
                    [718, 612, 568, 539, 497, 391, 222], bc_type='natural')
