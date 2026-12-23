"""Phase A, editable portrait anatomy. Everything is in frame.py millimetres.

Skull and soft tissue planes live in portrait_planes. The annular socket
and corneal work is in portrait_eyes. Topology and density are collected in
portrait_topology. Return a continuous outer skin up to the neck seam.
"""
import numpy as np
from scipy.interpolate import PchipInterpolator
from frame import SIDES
from portrait_eyes import eyelid, globe, brow
from portrait_planes import g, ramp, skull, x_to_u
from portrait_topology import Skin, angles
from surface import Part


_VERMILION = [0.,.017,.047,.103,.168,.225,.293,.345,.39,.44,.51,.58,.68,.84,1.]
_UPPER = PchipInterpolator(_VERMILION,[-.25,1.67,4.35,6.25,6.7,6.4,5.88,5.1,3.8,2.34,1.12,.62,.2,0.,0.])
_LOWER = PchipInterpolator(_VERMILION,[-.25,1.15,3.0,4.74,6.2,6.82,6.76,6.25,5.5,4.52,2.74,1.3,.26,0.,0.])


def _mouth(skin):
    pts,chart = skin.rim("lips")
    m = len(pts)
    a = angles(m)
    c,b = np.cos(a),np.sin(a)
    levels = {
        4: np.linspace(1.,0.,36)[1:],
        2: [ .88,.76,.68,.58,.51,.44,.39,.345,.293,.225,.168,.103,.067,.047,.017,0.],
        1: [ .79,.61,.50,.41,.33,.225,.14,.068,.025,0.],
        0: [ .66,.47,.33,.18,.064,0.],
       -1: [ .53,.27,.083,0.],
    }
    r = np.array(levels[skin.size.rings])[:,None]
    seam = (1679.25-1.9*c*c+.38*c-.81*g(c,.16)+.45*g(np.abs(c)-.29,.18)
            +.19*np.sin(7*c))
    x = 29.4*c + (pts[:,0]-29.4*c)*r
    z0 = seam+.28*b
    z = z0+(pts[:,2]-z0)*r
    # The peaks of the bow are offset from the labial tubercle.
    z += (.84*g(np.abs(c)-.225,.17)-.75*g(c,.13))*g(r-.39,.18)*np.maximum(0.,b)
    u = x_to_u(x,z)
    y = skull(u,z)[...,1]
    up = ramp(b,-.15,.15)
    relief = _UPPER(r)*up+_LOWER(r)*(1.-up)
    relief += .74*g(c,.25)*g(r-.15,.13)*up
    relief += .43*g(np.abs(c)-.28,.2)*g(r-.28,.21)*(1.-up)
    relief *= np.abs(b)**.82
    y -= relief*1.06
    y += (1.1*g(r,.056)+.95*g(r,.42)*g(np.abs(c)-1,.085))
    xyz = np.stack((x,y,z),axis=-1)
    # Reserve more UV room for the mouth return than its projected opening.
    uv = np.stack((c*(30.+17.*r),1678.8+b*(3.2+15.8*r)),axis=-1)
    vermilion = ramp(r,.51-.07*up,.35-.04*up)*(.45+.55*np.abs(b))
    color = 1.-vermilion[...,None]*[.14,.36,.28]
    color *= (1.-.67*g(r,.043))[...,None]
    ids = skin.stitch("lips",xyz,uv,color)
    # A closed mouth has an actual narrow return at the junction.
    k = m//2
    strip = [[0,1,m-1],[k-1,k,k+1]]
    for j in range(1,k-1):
        strip.extend(((j,j+1,m-j),(j+1,m-j-1,m-j)))
    skin.faces.append(ids[strip])


def _ear(skin,name,s):
    """Pinna. From its root over the rim, then down into the concha."""
    key = name+"_ear"
    pts,chart = skin.rim(key)
    a = angles(len(pts))
    c,b = s*np.cos(a),np.sin(a)
    k = skin.size.rings
    back = {4:9,2:6,1:4,0:3,-1:2}[k]
    front = {4:33,2:18,1:11,0:7,-1:4}[k]
    # Superior helix leans back. The lobule narrows toward the face.
    cy,cz = -55.6+.45*s,1735.1+.53*s
    r = np.linspace(1.,0.,front+1)[:-1,None]
    v = r*b
    u = r*c
    y = cy + (17.35+3.25*v)*u+5.46*v+1.47*v*v
    z = cz + (32.0+.41*s)*v-.9*u-1.68*ramp(v,.57,1.)
    # The upper root and folded rim, bifurcated antihelix, tragus and
    # antitragus all belong to the same continuous chart as the helix.
    x = 83.72 + 3.51*u + 2.1*v + 1.24*g(v+.70,.32)
    x += (6.2-3.15*g(v+.76,.4) - 4.2*g(u+.93,.37)*g(v+.12,.45))*g(r-.873,.127)
    x += 5.32*g(r-.58,.129)*ramp(u,-.34,.37)*ramp(v,-.65,-.14)
    x += 3.0*g(u-.17+.60*v,.155)*g(v-.45,.27)
    x += 2.15*g(v-.25+.33*u,.097)*g(u+.38,.43)
    x += 3.7*g(u+.63,.20)*g(v+.137,.153)
    x += 2.7*g(u-.135,.21)*g(v+.39,.13)
    x -= 3.86*g(u+.21,.25)*g(v+.12,.22)
    x += 1.93*g(u,.60)*g(v+.738,.24)
    # The larger helix tucks toward the mastoid where it bears the guard.
    x -= 3.34*ramp(u,-.55,.76)*g(v,.94)+1.25*g(v+.81,.30)
    x -= 1.76*ramp(r,1.04,.82)+1.2*g(v-.84,.36)
    x -= 1.04*ramp(v,.46,.85)
    face = np.stack((s*x,y,z),axis=-1)
    t = np.linspace(0.,1.,back+1)[1:-1,None,None]
    xyz = pts+(face[0]-pts)*t
    # A shallow reverse curve into the helix. At the free edge the back
    # and front meet along a lateral tangent rather than a pointed fold.
    xyz[...,0] += s*(.58*np.sin(t[...,0]*np.pi)-.22*np.sin(t[...,0]*np.pi*2.))
    xyz[...,1:] = pts[:,1:]+(face[0,:,1:]-pts[:,1:])*(1.-(1.-t)**1.7)
    xyz = np.concatenate((xyz,face))
    origin = [143.*s,1735.]
    q = np.linspace(1.,0.,len(xyz)+2)[1:-1,None,None]
    uv = origin+(chart-origin)*q
    ids = skin.stitch(key,xyz,uv)
    skin.pole(ids,[s*81.47,cy,cz],origin)


def _naris(skin,name,s):
    key = name+"_naris"
    pts,chart = skin.rim(key)
    q = np.array({4:[.97,.92,.85,.76,.66,.55,.42,.27,.15],
                  2:[.96,.85,.70,.50,.27],
                  1:[.90,.65,.34],0:[.85,.44],-1:[.64]}[skin.size.rings])[:,None,None]
    center = pts.mean(axis=0)
    origin = chart.mean(axis=0)
    xyz = center+(pts-center)*q
    # The free alar rim rounds back before the passage turns upward.
    xyz += [s*-.65,7.4,8.6]*(1.-q)**1.65
    xyz += [s*-.03,-.22,-.11]*g(q-.81,.12)
    uv = origin+(chart-origin)*q
    tint = np.ones_like(xyz)*(.13+.83*ramp(q,.32,1.))
    ids = skin.stitch(key,xyz,uv,tint)
    skin.pole(ids,center+[s*-.65,7.4,8.6],origin,(.11,.09,.08))


def anatomy(detail="study") -> list[Part]:
    skin = Skin(detail)
    eye_parts = []
    for name,s in SIDES.items():
        lashes = eyelid(skin,name,s)
        _ear(skin,name,s)
        _naris(skin,name,s)
        eye_parts.extend(globe(name,s,skin.size))
        eye_parts.extend(lashes)
    _mouth(skin)
    surface = skin.finish()
    return [surface,*eye_parts,*(brow(surface,n,s,skin.size) for n,s in SIDES.items())]


def costume(detail="study") -> list[Part]:
    from portrait_mask import costume as mask
    return mask(detail)
