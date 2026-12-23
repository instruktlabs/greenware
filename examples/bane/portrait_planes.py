"""Head planes in the shared millimetre frame.

The two arguments of the scalp chart are arc length around a neutral 84 mm
radius and longitudinal station. Front is zero. The last 37 mm of arc on
each side of the cut run along the nape. Station is height except for the
turn under the jaw. Keep anatomical detail in the chart so the face, socket
loops, ear roots and any subsequent fittings evaluate the same surface.
"""
import numpy as np
from scipy.interpolate import CubicSpline

R = 84.
ARC = np.pi * R
POLE = np.array([0., -63., 1868.])


def ramp(v, a, b):
    f = np.clip((v - a) / (b - a), 0., 1.)
    return f * f * (3. - 2. * f)


def g(t, w):
    return np.exp(-np.square(t / w))


# Station, breadth radius, anterior to posterior profile in plan at
# 0, 16, 30, 45, 60, 75, 90, 120, 150 and 180 degrees. The broad frontal
# plane breaks at the external orbital rim, flattens over the temples, and
# narrows again behind the mastoid. Values include the cheeks but exclude
# nose, lips, brow pads and eyelids, all of which have their own planes.
_AZ = np.array([0, 16, 30, 45, 60, 75, 90, 120, 150, 180])
_GRID = np.array([
    [1617, 78.4,-120.0,-117.3,-110.1, -98.0,-82.0,-63.5,-44.6, -7.6,19.0,29.9],
    [1622, 77.5,-124.5,-120.5,-111.8, -98.7,-82.5,-64.0,-45.5, -8.9,17.0,28.0],
    [1627, 76.4,-135.5,-131.0,-117.0,-101.5,-84.6,-65.8,-47.5,-11.0,14.0,25.8],
    [1631, 75.5,-151.0,-144.0,-125.5,-106.5,-87.8,-67.8,-49.0,-12.8,12.5,24.0],
    [1636, 74.3,-161.3,-156.5,-137.8,-114.0,-91.7,-69.6,-50.5,-14.4,10.8,22.7],
    [1644, 73.4,-168.2,-163.5,-149.1,-127.7,-99.7,-74.6,-52.1,-15.7, 9.0,20.5],
    [1652, 73.4,-169.7,-164.5,-151.8,-133.4,-108.,-79.7,-54.0,-17.0, 7.5,18.3],
    [1662, 73.8,-168.6,-164.6,-153.6,-136.8,-113.,-83.0,-56.0,-18.6, 6.6,16.5],
    [1677, 74.9,-168.4,-165.1,-155.3,-140.2,-117.,-87.6,-58.4,-19.2, 6.0,14.8],
    [1692, 75.8,-169.8,-165.9,-156.2,-141.3,-119.,-89.8,-60.8,-19.6, 6.2,14.9],
    [1708, 77.4,-169.6,-166.1,-157.7,-144.5,-121.,-90.8,-63.3,-18.4, 7.2,16.9],
    [1722, 79.2,-169.9,-166.8,-161.7,-149.3,-126.,-92.3,-65.0,-17.9, 8.6,19.0],
    [1735, 80.4,-170.0,-167.8,-162.6,-151.6,-126.,-94.0,-66.5,-17.1,10.9,22.3],
    [1746, 80.8,-170.0,-165.9,-160.6,-149.9,-125.,-94.2,-67.7,-16.0,12.2,23.1],
    [1757, 81.2,-169.8,-162.7,-157.3,-147.9,-123.,-94.7,-69.0,-15.3,12.6,23.8],
    [1771, 83.1,-176.5,-171.1,-165.9,-154.3,-125.,-96.4,-70.2,-14.6,13.0,24.9],
    [1782, 84.0,-176.7,-172.7,-164.7,-150.3,-124.,-96.5,-70.5,-14.3,12.5,24.7],
    [1796, 82.7,-173.2,-170.7,-162.2,-147.4,-124.,-96.2,-70.0,-15.5,11.1,22.9],
    [1812, 78.3,-167.2,-164.0,-155.7,-140.2,-119.,-94.8,-68.9,-17.2, 8.0,19.6],
    [1826, 72.4,-159.2,-155.3,-146.0,-131.9,-113.,-90.0,-67.2,-20.9, 4.3,15.1],
    [1839, 63.7,-146.8,-143.4,-134.9,-121.6,-105.,-85.3,-65.6,-25.0,-1.8, 7.4],
    [1851, 51.8,-131.7,-129.0,-121.4,-109.9, -96.,-80.0,-64.4,-34.0,-13.,-5.9],
    [1860, 37.6,-113.0,-111.2,-105.2, -97.0, -86.,-75.5,-63.5,-42.2,-26.,-21.2],
    [1866, 19.7, -89.2, -88.1, -85.3, -81.6, -76.,-69.6,-63.1,-52.0,-43.,-40.6],
    [1868,  0.0, -63.0, -63.0, -63.0, -63.0, -63.,-63.0,-63.0,-63.0,-63.,-63.0],
], dtype=float)

# Match both the position and derivative of the shared neck ring. A square
# root parameter approaching the crown produces a round, smooth pole.
_START = np.array([[1604+d, 80-.12*d, *(-42-.20*d-(76-.08*d)*np.cos(np.radians(_AZ)))]
                   for d in (0., 3., 8.)])
_GRID = np.vstack((_START, _GRID))
_ARC = np.radians(_AZ)*R
_ANGLE = CubicSpline(_ARC, _GRID[:, 2:], axis=1, bc_type='clamped')
_BREADTH = CubicSpline(-np.sqrt(1868-_GRID[:, 0]), _GRID[:, 1])
_PROFILE = CubicSpline(-np.sqrt(1868-_GRID[:, 0]), _ANGLE.c.transpose(2, 0, 1))


def width(q):
    return _BREADTH(-np.sqrt(np.maximum(1868 - q, 0.)))


def x_to_u(x, q):
    return np.arcsin(np.clip(x/width(q), -1., 1.)) * R


def _base_y(arc, q):
    i = np.minimum(np.searchsorted(_ARC[1:], arc), len(_ARC)-2)
    # Select a single angular interval per vertex before evaluating the
    # longitudinal splines. This avoids a full N x 4 x 9 intermediate.
    t = -np.sqrt(np.maximum(1868-q, 0.))
    j = np.clip(np.searchsorted(_PROFILE.x[1:], t), 0, len(_PROFILE.x)-2)
    d = (t - _PROFILE.x[j])[..., None]
    c = _PROFILE.c
    b = ((c[0, j, :, i]*d + c[1, j, :, i])*d + c[2, j, :, i])*d + c[3, j, :, i]
    h = arc - _ARC[i]
    return ((b[..., 0]*h + b[..., 1])*h + b[..., 2])*h + b[..., 3]


def brow_line(x, s):
    """Compressed medially, crest slightly higher on anatomical left."""
    return (1769.1 + 2.47*g(x-46.,14.9) - 2.39*g(x-61.,7.82)
            - 4.31*g(x-19.,14.7) - .31*g(x-31.,5.) + .29*g(x-52.,5.3)
            + s*(.12+.52*g(x-43.,11.)-.48*g(x-24.,9.)))


def corrugator(x,z):
    """Oblique frown where compression escapes the edge of the headband."""
    a,s = np.abs(x),np.tanh(x/8.)
    depth = z-1778.
    cut = a-22.9-.43*depth-.002*depth**2-1.1*s
    cut -= .61*np.sin(.32*depth+.88*s)*g(depth,9.8)
    fall = g(z-1778.-1.87*s,12.4)*ramp(a,14.,20.)
    side = a-31.3-.63*(z-1778.)-.72*s+.36*np.sin(z*.61)
    side_fall = g(z-1777.6+.93*s,8.1)*ramp(a,21.,28.)
    return cut,fall,side,side_fall


def temple(u,z,scale=1.,irregular=0.):
    """The higher temporal branch shows farther back on the shaved right side."""
    a,s = np.abs(u),np.tanh(u/12.)
    offset = a-133.+7.8*s
    line = offset-.42*(z-1811.)-2.1*np.sin(.15*(z-1810.)+.62*s)
    line += .88*np.sin(.37*(z-1809.)-.21*s)
    vessel = g(line+irregular,2.52*scale)*g(z-1811.+3.*s,25.)
    branch = z-1812.-.56*offset+.82*np.sin(offset*.39)-1.8*s
    branch += .46*np.sin(offset*.81+.71*s)
    vessel += .77*g(branch+irregular,1.89*scale)*g(offset+7.,15.)*ramp(offset,4.,-3.)
    branch = z-1792.+.08*offset+.22*np.cos(offset*.5)-3.19*s
    vessel += .59*g(branch+irregular,1.71*scale)*g(offset-11.,18.)*ramp(offset,-9.,0.)
    return vessel*(.89-.17*s)*ramp(z,1778.,1791.)*ramp(z,1840.,1826.)


def nape(u,q):
    """Paired cervical muscles taper toward the occiput.

    Keep the shoulder volume in the common torso-to-head displacement.
    These smaller rises emerge above the shared seam and fade under the pad.
    """
    d = ARC-np.abs(u)
    crest = 36.-.184*(q-1604.)+.72*np.sin(u/R)
    paired = g(d-crest,23.)+g(d+crest,23.)
    swell = 3.3*paired-1.18*g(d,11.6)
    return swell*g(q-1660.,49.)*ramp(q,1607.,1635.)*ramp(q,1699.,1678.)*ramp(d,130.,99.)


def scar_field(x,y,z):
    """Healed posterior scar in rest mm. Return coverage, rise and fine relief.

    A single old incision runs from beneath the cushion down towards the
    collar. Its edges pucker at intervals, losing relief near the shirt.
    """
    x,y,z = np.broadcast_arrays(x,y,z)
    field = np.zeros((3,)+x.shape,dtype=float)
    inside = (abs(x)<21.) & (y>0.) & (z>1587.) & (z<1709.)
    if not np.any(inside):
        return field
    X,Y,Z = x[inside],y[inside],z[inside]
    t = 1705.-Z
    strength = ramp(Z,1587.,1608.)*ramp(Z,1709.,1700.)*ramp(Y,0.,11.)
    upper = ramp(Z,1600.,1695.)
    center = (.31+1.23*np.sin(.088*t-.43)+.48*np.sin(.251*t+.64)
              -.36*np.cos(.365*t+.26)+.18*np.sin(.63*t+.3))
    d = X-center
    w = 2.15+1.93*upper+.33*np.sin(t*.44)+.33*np.cos(t*.217)
    mark = (g(t-12.6,2.2)+g(t-29.4,2.75)+.76*g(t-38.6,1.8)
            +.83*g(t-57.1,2.3)+.6*g(t-71.4,2.7)+.48*g(t-86.2,2.6))
    w += .89*mark
    # Transition from a small pale raised ridge to the finer line down its
    # centre. Break up both edges without a regular pattern of stitches.
    ridge = g(d,1.12*w)
    centerline = g(d+.25*np.sin(.81*t),.28*w+.18)
    border = g(abs(d)-1.13*w,1.28)
    nick = mark*g(d-.46*np.sin(t),w*1.25)
    volume = (.79+1.03*upper+.14*np.sin(t*.33)+.17*mark)
    rise = (volume*ridge-.33*centerline-.17*border+.21*nick)*strength
    detail = (.051*ridge-.098*centerline+.057*nick-.018*border)*strength
    mask = np.clip((1.04*ridge+.13*nick-.21*centerline)*strength,0.,1.)
    field[:,inside] = np.stack((mask,rise,detail))
    return field


def scar_mask(x,y,z):
    """Coverage in [0,1] on fitted rest positions, in frame millimetres."""
    return scar_field(x,y,z)[0]


def scar_on_chart(x,y,q):
    # The broad fitted rise lifts the cut by 5 mm where it meets the trunk.
    return scar_field(x,y,q+5.16*g(q-1604.,29.))


def forehead(x,z):
    """Shared position and extent of the frontalis folds in skin and relief."""
    for level,reach,amplitude,phase in ((1790.3,59.,.86,.0),(1798.7,56.,.70,1.7),
                                        (1807.2,51.,.49,-.7),(1813.8,46.,.28,2.2)):
        line = z-(level+1.4*g(x+12.,14.)-.00186*x*x+.52*np.sin(x/7.1+phase)
                  +.92*g(x-29.-phase,12.)+.24*np.cos(x/2.8-.38*phase))
        loss = .91+.17*np.cos(x*.111+phase)-.31*g(x-24.+phase*17.,8.)
        yield line,amplitude*loss*g(x+3.,reach)


# Projection from the premaxilla. Rows follow the columella, underside,
# domes, alar rim, lateral cartilages and dorsal ridge up to the glabella.
# A transverse section can have several crests near the alar groove.
_NX = np.array([0.,3.,6.,9.,12.,15.,18.,21.,24.,28.])
_NOSE = np.array([
  [1692., 0., 0.,  0.,  0.,  0.,  0.,  0.,  0., 0.,0.],
  [1697., .5, .4,  .2,  .2,  .3,  .6,  .5,  .2, 0.,0.],
  [1700.,4.1,2.4, 1.6, 2.0, 2.3, 2.3, 2.0,  .7,-.2,0.],
  [1702.,8.3,6.5, 5.9, 5.9, 6.4, 6.2, 4.9, 2.2,-.3,0.],
  [1704.,14.,13.,12.3,10.9, 9.1, 9.0, 8.6, 4.6,-.1,0.],
  [1707.,21.,21.,19.5,16.3,12.8,12.6,11.7, 7.2, .6,0.],
  [1711.,25.,25.,23.4,19.5,14.5,14.4,13.6, 8.9,1.4,0.],
  [1715.,26.,26.,24.7,20.2,14.4,13.0,12.4, 7.4,1.1,0.],
  [1719.,25.,25.,23.3,18.3,12.0, 9.1, 7.7, 3.5, .3,0.],
  [1724.,23.,22.,18.7,13.7, 8.3, 5.1, 2.7, 1.0, .0,0.],
  [1731.,20.,19.,15.8,11.0, 6.7, 3.7, 1.9,  .6, .0,0.],
  [1741.,15.,14.,11.3, 7.4, 4.1, 2.2, 1.1,  .4, .0,0.],
  [1751.,9.1,8.6, 7.2, 5.0, 3.0, 1.4,  .6,  .1, .0,0.],
  [1759.,5.4,5.1, 4.3, 3.1, 1.8,  .9,  .3,  .1, .0,0.],
  [1768.,1.8,1.6, 1.2,  .8,  .4,  .2,  .0,  .0, .0,0.],
  [1780., .0, .0,  .0,  .0,  .0,  .0,  .0,  .0, .0,0.],
])
_SECTION = CubicSpline(_NX,_NOSE[:,1:],axis=1,bc_type="clamped")
_DORSUM = CubicSpline(_NOSE[:,0],_SECTION.c.transpose(2,0,1),bc_type="clamped")


def nasal(x,q):
    x = np.abs(x-.86*g(q-1732,14.)+.37*g(q-1714.,5.))
    x = np.minimum(x,28.)
    q = np.clip(q,1692.,1780.)
    i = np.minimum(np.searchsorted(_NX[1:],x),len(_NX)-2)
    j = np.minimum(np.searchsorted(_DORSUM.x[1:],q),len(_DORSUM.x)-2)
    d = (q-_DORSUM.x[j])[...,None]
    c = _DORSUM.c
    b = ((c[0,j,:,i]*d + c[1,j,:,i])*d+c[2,j,:,i])*d+c[3,j,:,i]
    h = x-_NX[i]
    return ((b[...,0]*h+b[...,1])*h+b[...,2])*h+b[...,3]


def features(x, q):
    """Plane changes and soft tissue in front of the cheek meridian."""
    s = np.tanh(x/5.)
    a = np.abs(x)
    # Corrugator against the frontal bone, brow pads, outer hood and the
    # shallow depression above the orbital arch. The age lines lose strength
    # toward the temples. They do not encircle the head.
    b = q-brow_line(a, s)
    relief = 7.55*g(b-.84, 8.4)*g(a-29, 25) + 3.24*g(b+1.0, 5.7)*g(a-51, 11)
    relief += 3.83*g(a-11.0-.17*(q-1776), 6.8)*g(q-1777, 10.7)
    relief += 2.13*g(a-8.7,10.)*g(q-1768.6,6.7)
    relief += 2.78*g(a-24.,12.)*g(q-1765.1-.32*(a-23),4.41)
    relief += 1.18*g(a-41.,8.1)*g(q-1773.7-.18*(a-37.),5.)
    relief -= 1.24*g(a-34, 19)*g(b-10.4, 5.7)
    relief -= 1.20*g(a-3.5-.20*(q-1776)-s*.33, 1.6)*g(q-1780, 9.)
    line,fall,line2,fall2 = corrugator(x,q)
    relief += (1.11*g(line+2.9,3.14)-1.48*g(line,2.03)+.87*g(line-3.47,3.03))*fall
    relief -= .91*g(line2,1.55)*fall2
    relief += 1.16*g(a-23, 22)*g(q-1807, 14)
    relief -= 1.56*g(a-56, 8.2)*g(q-1796, 22)
    relief += .81*g(a-44.,13.)*g(q-1809.-2.7*s,18.)
    # The lateral canthus pulls across the upper cheek. Its small folds
    # fan outward and fade before the temple instead of following a ring.
    fan = g(a-55.,7.65)
    for slope,level,peak in ((.34,1758.,.28),(.11,1756.,.34),(-.27,1754.7,.39)):
        mark = q-level-slope*(a-52.)-.27*s+.32*np.sin(a*.63)
        relief += peak*(.48*g(mark-1.22,1.10)-g(mark,.74))*fan
    for line,d in forehead(x,q):
        relief += d*(.49*g(line-1.55, 1.78)-g(line,1.08))
    # Zygoma, buccal fat, jaw muscle and the change into the nasolabial fold.
    # Oblique break of the cheekbone and its flatter anterior plane.
    # Transition towards the temple above it and the buccal hollow below.
    malar = q-1728.5-.44*(a-43.)-.85*s
    relief += 2.12*g(a-46.,23.)*g(malar,22.)
    relief += (1.36*g(malar-6.1,9.7)-.74*g(malar+8.,10.))*g(a-50.,22.)
    relief += 1.09*g(a-58.,12.)*g(q-1744.,11.)
    relief -= 1.26*g(a-56, 15)*g(q-1701-.45*(a-56), 21)
    relief += 2.1*g(a-60, 10)*g(q-1677, 18)
    relief += 1.4*g(a-29, 13)*g(q-1713-.5*(a-29), 14)
    line = a - (23.7 + .54*(1703-q) - .0054*(1703-q)**2 + .34*s)
    relief += (1.7*g(line-5.3, 8.1)-.69*g(line, 2.9))*g(q-1694, 22)
    # Muzzle, philtrum, labiomental sulcus and two mentalis pads.
    relief += 3.05*g(a, 26)*g(q-1684, 17)
    relief += (1.4*g(a-5.-.14*(1696-q), 2.45)-.64*g(a, 2.6))*g(q-1695, 9.)
    relief -= 1.55*g(q-1661.4-.006*a*a, 4.5)*g(a, 18.)
    relief += 1.1*g(a-9, 10.)*g(q-1647, 11.)
    relief -= .65*g(a, 4.2)*g(q-1643.8, 5.2)
    relief -= 1.25*g(a-31.5-.14*(1672-q), 3.5)*g(q-1671, 9.)
    relief += nasal(x,q)
    return relief


def skull(u, q):
    u, q = np.broadcast_arrays(np.asarray(u, float), np.asarray(q, float))
    t, a = u/R, np.abs(u)
    x = width(q)*np.sin(t)
    y = _base_y(a, q)
    # Jaw border rises from the chin to the gonial angle, then releases
    # into the neck. Its underside turns gently back under the chin.
    lift = ramp(q,1608,1628)*g(q-1632,33)
    z = q + (15.1*g(a-97, 42) - 1.*g(a, 22))*lift
    z += (.30*(a-11.45)-.62)*g(a-11.45,6.1)*g(q-1706.2,4.1)
    x += np.tanh(u/5.)*(1.45*g(a-101, 25)*g(q-1658, 21)
                       - 2.3*g(a-104, 25)*g(q-1631, 16))
    # The hook under the lateral jaw, masseter and preauricular hollow.
    x += np.tanh(u/5.)*(1.6*g(a-91,25)*g(q-1682,27) - 2.75*g(a-130,16)*g(q-1726,27))
    x -= np.tanh(u/5.)*(3.08*g(a-119,36)*g(q-1667.,26.)+1.7*g(a-147.,22.)*g(q-1738.,35.))
    x -= np.tanh(u/5.)*1.65*g(a-96, 13)*g(q-1779,22)
    y -= features(x, q)*ramp(a,124,82)
    # Small left-right differences in the parietal bulge and masseter.
    x += .58*g(q-1797,53)*g(a-134,55) - .49*g(q-1693,33)*g(a-73,34)
    # Shallow temporal depression, saddle of the temporal line and parietal
    # ridge. Their level and relief differ on the two sides of the skull.
    side = np.tanh(u/8.)
    hollow = g(a-101.,23.8)*g(q-1794.-2.1*side,20.)
    ridge = g(q-1814.-.35*(a-92.)-2.7*side,8.9)*g(a-108.,35.)
    x += side*(-2.11*hollow+1.32*ridge-.66*g(a-141.,12.)*g(q-1811.,25.))
    x += side*(.73*temple(u,q)+.84*g(a-122.,13.7)*g(q-1790.+.23*(a-121.),14.5))
    arch = q-1781.-.22*(a-101.)-1.21*side
    x += side*(1.08*g(arch,8.8)-.43*g(arch-10.8,6.6))*g(a-102.,26.1)
    y += 1.42*g(a-83.,14.)*g(q-1785.+.27*(a-84.),19.)
    # Preserve exact x in the eye and mouth charts, which supply their own
    # local relief. Position and tangent of the neck belong to frame.seam.
    x = width(q)*np.sin(t) + (x-width(q)*np.sin(t))*ramp(a,69,91)
    # The line of the sternomastoid travels from the clavicle toward
    # the mastoid. Its two heads merge as they turn behind the jaw angle.
    # Use the actual radial direction here even where the lower neck
    # enters the front chart, tapering away before the mouth loops.
    band = a-73.25-.632*(q-1604.)-1.4*side*g(q-1641.,22.)
    span = 14.2+2.8*g(q-1648.,21.)
    scm = (3.86*g(band,span)+1.66*g(band-17.,12.)*g(q-1621.,23.)
           -1.18*g(band+18.,11.)-1.12*g(band-31.,14.))*g(q-1644.,46.)
    scm *= ramp(q,1696.,1665.)*ramp(a,47.,68.)
    x += scm*np.sin(t)
    y -= scm*(np.cos(t)+.40*g(q-1649.,37.))
    swell = nape(u,q)
    x += swell*np.sin(t)
    y -= swell*np.cos(t)
    f = ramp(q,1607,1619)
    d = q-1604
    x = (80-.12*d)*np.sin(t)*(1.-f)+x*f
    y = (-42-.2*d-(76-.08*d)*np.cos(t))*(1.-f)+y*f
    y += scar_on_chart(x,y,q)[1]*ramp(q,1607.,1622.)
    return np.stack((x,y,z), axis=-1)
