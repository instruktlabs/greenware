"""Measured mask envelopes. x increases to anatomical left.

The guard chart u advances from the coupling on the jaw to the nape.
The crown chart s follows the centreline from between the eyes to the
back of the head. Outward offsets h are in millimetres.
"""
import numpy as np
from scipy.interpolate import CubicSpline, PchipInterpolator
from portrait_mask_tools import plate, path_spline, size, unit
from portrait_planes import g, ramp, width, skull, x_to_u


def symmetric(edge):
    p = np.asarray(edge,float)
    return np.concatenate((p,p[::-1]*[-1.,1.]))


_CENTER = PchipInterpolator(
    [1610,1616,1622,1631,1644,1660,1678,1694,1708,1716,1723,1733,1746,1755,1762],
    [-149.,-165.,-178.,-187.,-192.,-193.,-193.,-198.,-203.5,-204.,-203.,-198.,-190.5,-183.5,-181.])
_DEPTH = PchipInterpolator([1610,1623,1640,1660,1684,1704,1719,1741,1762],
                            [11.,14.,17.,17.,18.,25.,29.,24.,15.])


def front(x,z,h=0.):
    x,z,h = np.broadcast_arrays(x,z,h)
    curve = _DEPTH(z)*(x/44.)**2
    y = _CENTER(z)+curve
    return np.stack((x,y-h,z),axis=-1)


# Sidewall stations use the upper and lower edges of the rigid guard,
# read in both profile and front. The bottom returns under the mandible.
# u, x bottom, y bottom, z bottom, x top, y top, z top
_SIDE = np.array([
    [ 34,32,-162,1623,30,-188,1735],
    [ 43,39,-156,1626,39,-178,1729],
    [ 54,47,-148,1634,49,-168,1714],
    [ 65,55,-139,1642,58,-157,1710],
    [ 78,64,-126,1651,69,-143,1716],
    [ 91,71,-112,1660,77,-127,1725],
    [104,77, -98,1669,83,-108,1737],
    [116,81, -83,1676,88, -89,1748],
    [130,84, -67,1684,91, -72,1759],
    [144,84, -52,1692,92, -56,1769],
    [156,82, -38,1696,90, -42,1776],
    [170,78, -25,1700,86, -27,1781],
    [184,72, -12,1703,80, -12,1776],
    [198,62,   1,1706,70,   1,1764],
    [210,53,  11,1708,60,  12,1757],
])
_SIDE_SPLINE = CubicSpline(_SIDE[:,0],_SIDE[:,1:],bc_type="natural")


def side(u,z,h=0.,s=1):
    u,z,h = np.broadcast_arrays(u,z,h)
    p = _SIDE_SPLINE(u)
    v = (z-p[...,2])/(p[...,5]-p[...,2])
    x,y = np.moveaxis(p[...,:2]+(p[...,3:5]-p[...,:2])*v[...,None],-1,0)
    # Bow the sheet over the pinna. It seats ahead of the tragus and
    # turns behind the helix, leaving the ear itself fully modelled.
    x += (1.25+6.9*g(u-148,27))*4.*v*(1.-v)
    x += 3.5*g(u-142,30.)*g(z-1761.,13.)
    x += 3.4*g(u-116,24.)*g(z-1682.,19.)
    x += 2.0*g(u-148,26.)*g(z-1738.,25.)
    x += 2.0*g(u-156,18.)*g(z-1743.,31.)+2.3*g(u-146,19)*g(z-1704.,12.)
    # The rigid guard flattens over the padded ear and closes back toward
    # the temple. Leave headroom for the overlaid anchor and its screw.
    x = np.minimum(x,88.8)+4.02*np.tanh(np.maximum(x-88.8,0.)/4.02)
    x -= 4.6*ramp(z,1765.,1779.)*g(u-152.,35.)
    x += 1.15*g(u-150.,14.)*g(z-1763.,8.)
    # The rolled lower lip follows the buccal hollow and returns in
    # front of the masseter. Keep a sight line to cheek through the cut.
    x -= 4.23*g(u-84.,22.)*g(z-1686.,25.)
    y -= (1.7+2.2*g(u-58,26))*4.*v*(1.-v)
    tilt = np.clip(.0131*(u-141),-1.01,.87)
    # The guard overlaps the rear cushion in a stepped lap. Its previous
    # surfaces shared the same radius and cut through one another slightly.
    h = h+3.13*ramp(u,164.,182.)
    return np.stack((s*(x+np.cos(tilt)*h),y+np.sin(tilt)*h,z),axis=-1)


_PATH = np.array([
    [-183.,1753.],[-184.1,1764.],[-182.6,1778.],[-178.6,1796.],
    [-172.5,1812.],[-164.6,1826.],[-151.7,1841.],[-134.5,1855.],
    [-115.,1864.9],[-91.,1870.8],[-64.,1873.2],[-39.,1870.8],
    [-17.,1863.3],[1.,1852.7],[15.5,1837.],[24.5,1818.],
    [29.4,1797.],[30.3,1776.],[29.4,1754.],[25.6,1733.],[22.,1710.],
])
_T = np.r_[0.,np.linalg.norm(np.diff(_PATH,axis=0),axis=1).cumsum()]
_ARC = CubicSpline(_T,_PATH,bc_type="natural")
_SPAN = PchipInterpolator(_T,[10.5,11.4,13.6,16.7,19.1,21.8,25.1,30.,34.1,
                            36.1,36.7,36.4,35.4,34.1,32.7,31.3,29.,28.5,29.,31.,33.])
_CURVE = PchipInterpolator(_T,[39.,45.,53.,67.,73.,75.,75.,76.,79.,85.,88.,
                              87.,83.,78.,76.,75.,75.,75.,76.,74.,72.])


def crown(x,w,h=0.):
    x,w,h = np.broadcast_arrays(x,w,h)
    y,z = np.moveaxis(_ARC(w),-1,0)
    dy,dz = np.moveaxis(unit(_ARC(w,1)),-1,0)
    off = h-x*x/(2.*_CURVE(w))+5.68*g(w-23.,13.)+1.62*g(w-52.,21.)
    off += 1.25*g(w-16.,8.8)
    off += 3.61*ramp(w,289.,331.)
    return np.stack((x,y-dz*off,z+dy*off),axis=-1)


def rear(u,z,h=0.):
    u,z,h = np.broadcast_arrays(u,z,h)
    t = u/89.
    y0 = 89.7+5.55*g(z-1767,56.)-10.*ramp(z,1796.,1828.)
    return np.stack(((94.2+h)*np.sin(t),-64.5+(y0+h)*np.cos(t),z),axis=-1)


def brow_pad(detail):
    """A compressed strip following the nasal bridge and the brow.

    Project onto the same sagittal planes as the scalp and leave a small
    allowance for the difference between the fitted profile and the mesh.
    """
    clearance = size(detail,.52,.68,.39,1.10,1.84)
    def project(x,w,h):
        back = crown(x,w,-3.4)
        z = back[...,2]
        y = skull(x_to_u(x,z),z)[...,1]
        normal = unit(_ARC(w,1))[...,1]
        fold = 1.33*g(np.abs(x)-4.,3.45)*g(z-1777.,5.4)
        # At full density the first frontalis fold has a distinct lip.
        # Hold the pad against the peaks on either side of that crease.
        if detail=="master":
            fold += .45*g(z-1789.6,2.42)
        depth = 1.39+np.maximum(.89,(y-back[...,1])*normal-clearance-fold)
        return crown(x,w,-2.01+depth*h/3.5)
    edge = symmetric([(6.8,1.8),(7.8,9.),(8.7,21.),(10.1,42.),
                      (9.8,58.),(7.4,69.),(4.6,75.)])
    return plate("brow_pad","rubber",detail,project,edge,
                 thick=3.5,bevel=.81,corner=2.1,step=1.65)


def nose_pad(detail):
    """The smaller saddle spans the remaining transition to the muzzle."""
    allowance = size(detail,.57,.69,.41,.95,1.53)
    def project(x,z,h):
        p = front(x,z,-1.73)
        y = skull(x_to_u(x,z),z)[...,1]
        span = np.maximum(2.32,y-p[...,1]-allowance)
        p[...,1] -= span*h/4.2
        return p
    edge = symmetric([(6.4,1733.3),(9.1,1742.),(8.4,1748.),
                      (6.8,1751.8),(4.73,1753.75)])
    return plate("nose_pad","rubber",detail,project,edge,thick=4.2,
                 bevel=.83,corner=1.52,step=.82 if detail=="far" else 1.59)


def plate_set(detail):
    visor = symmetric([(10.4,1757.),(15.8,1748.7),(33.,1741.8),(40.1,1735.1),
                       (46.1,1722.),(54.5,1693.),(53.,1679.5),(47.1,1662.),
                       (47.9,1644.5),(41.,1631.),(30.,1619.),(17.,1615.)])
    mouth = symmetric([(26.,1694.),(29.,1687.),(27.,1677.),(22.,1668.)])
    out = [plate("muzzle","blacksteel",detail,front,visor,windows=[mouth],
                 thick=3.1,bevel=1.04,corner=4.4,step=3.5)]
    band = symmetric(np.column_stack((_SPAN(_T[:-3]),_T[:-3])))
    out.append(plate("headband","crown",detail,crown,band,
                     thick=3.4,bevel=1.22,corner=3.4,step=3.2 if detail=="far" else 5.8))
    pad = symmetric([(28.,1799.),(35.,1794.),(41.,1786.),(54.,1778.),(73.,1774.),
                     (94.,1770.),(100.,1761.),(102.,1735.),(99.,1713.),
                     (86.,1700.),(61.,1697.),(36.,1703.),(17.,1706.)])
    out.append(plate("nape_pad","rubber",detail,rear,pad,
                     thick=4.15,bevel=1.66,corner=5.0,step=3.7 if detail=="far" else 6.,flip=True))
    guard = [(40.,1631.),(46.,1629.),(66.,1642.),(93.,1661.),(118.,1677.),
             (158.,1696.),(184.,1703.),(196.,1710.),(199.,1723.),(193.,1759.),
             (180.,1772.),(166.,1780.),(157.,1776.),(119.,1750.),(83.,1719.),
             (67.,1709.),(58.,1710.),(46.,1726.),(39.,1717.)]
    cut = [(60.,1668.),(64.,1666.),(89.,1682.),(90.,1699.),(86.,1701.),(60.,1688.)]
    for name,s in (("left",1),("right",-1)):
        def project(u,z,h):
            return side(u,z,h,s)
        out.append(plate(name+"_guard","enamel",detail,project,guard,windows=[cut],
                         thick=3.14,bevel=1.19,corner=3.7,step=2.8 if detail=="far" else 4.1,flip=s<0))
    return out


def grille(detail):
    """A staggered array of punched openings in front of a recessed filter."""
    slots = symmetric([(26.,1695.),(29.,1687.),(27.,1677.),(23.,1667.)])
    parts = []
    shell = plate("filter","dark",detail,front,slots,thick=1.9,bevel=.60,
                  h=-5.7,step=5.,corner=4.)
    parts.append(shell)
    holes = []
    n = size(detail,10,7,16,6,5)
    pitch = size(detail,4.45,4.45,4.45,6.5,9.6)
    circle = np.arange(n)*2*np.pi/n
    for row in range(-3,4):
        z = 1681.7+row*pitch*.85
        if z<1671. or z>1692.:
            continue
        for c in range(-6,7):
            x = pitch*(c+.5*(row%2))
            if abs(x)>24.-.28*max(1680.-z,0.):
                continue
            r = min(pitch*.32,2.11)
            holes.append(np.column_stack((x+r*np.cos(circle),z+r*np.sin(circle))))
    parts.append(plate("grille","steel",detail,front,slots,windows=holes,step=2.8,
                       thick=1.12,bevel=.13,corner=3.75,h=-3.17,grille=True))
    return parts


def under_chin(detail):
    """Turn the lower edge back under the chin and into the cheek plate."""
    def cup(x,y,h):
        x,y,h = np.broadcast_arrays(x,y,h)
        z = 1614.75+.0146*(y+159.)**2+.0068*x*x
        return np.stack((x,y,z-h),axis=-1)
    edge = symmetric([(17.,-177.),(31.,-171.),(41.,-160.),(43.,-149.),
                      (37.,-142.5),(22.,-143.5),(11.,-143.5)])
    return plate("chin_return","blacksteel",detail,cup,edge,
                 thick=5.15,bevel=1.41,corner=4.,step=4.0,flip=True)


def gasket(name,s,detail):
    """Rolled pad closing the daylight between the upper guard and temple."""
    def project(u,v,h):
        z = np.interp(u,[52.,58.,67.,83.,119.,157.,166.,180.,193.],
                     [1718.,1710.,1709.,1719.,1750.,1776.,1780.,1772.,1759.])
        depth = 4.6+2.4*g(u-119,19)-3.75*g(u-140,11)
        depth += (1.36+1.92*ramp(v,2.,9.))*g(u-130.,7.2)
        p = side(u,z+np.clip(v,-4.8,1.),-1.33+h*depth/3.52,s)
        p[...,2] = z+v
        floor = width(z+v)-.46
        inner = side(u,z+np.clip(v,-4.8,1.),-1.33-depth,s)[...,0]*s
        fill = ramp(u,110.,118.)*ramp(u,133.,126.)
        p[...,0] += s*(-h/3.52)*(floor-inner)*fill
        return p
    edge = [(54.,-4.8),(132.,-4.8),(140.,-2.8),(144.,2.6),(139.,5.7),
            (128.,10.55),(115.,8.1),(97.,4.0),(75.,2.26),(56.,.75)]
    return plate(name+"_comfort_edge","rubber",detail,project,edge,
                 thick=3.52,bevel=.83,corner=1.6,step=2.9,flip=s<0)


def yoke(name,s,detail):
    """Side of the oral shell extending beneath both cheek couplings."""
    def project(u,z,h):
        start = front(s*(31.+.096*(z-1660.)),z,2.27)
        end = side(64.,z,1.47,s)
        t = u/29.
        p = start+(end-start)*t[...,None]
        bend = h+3.0*(4.*t*(1.-t))
        p[...,0] += s*.68*bend
        p[...,1] -= .76*bend
        return p
    edge = [(0.,1628.),(21.,1633.),(29.,1646.),(29.,1664.),(25.,1673.),
            (23.,1691.),(28.,1702.),(16.,1713.),(0.,1717.)]
    return plate(name+"_yoke","blacksteel",detail,project,edge,thick=2.91,
                 bevel=.86,corner=2.3,step=3.6,flip=s<0)
