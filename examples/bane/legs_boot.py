"""A pair of boots on one last, built around the sock and the toe pivot.

All pattern functions use local millimetres before the final toe rotation.
The upper travels from a rolled cuff to the welt. Lower layers have a
different plan for each tread, with a deep recess under the arch.
"""
from __future__ import annotations

import numpy as np
from scipy.interpolate import PchipInterpolator

from frame import JOINTS, SIDES
from legs import _faces, _tube
from legs_anatomy import bell, ramp, lobe
from legs_fabric import _stack, _dart
from legs_tools import Pieces, grid, leather, pipe, rounded, unit
from legs_uv import vertex_normals

PI = np.pi
# Nominal height, toe, heel, and side radius. A separate forepart swells
# at the ball of the foot. More rings around the toe spring and instep.
_LAST = np.array([
    [28,  -229, 76,  49],
    [35,  -231, 77,  50],
    [47,  -231, 77,  51],
    [58,  -230, 75,  51],
    [67,  -228, 73,  50],
    [75,  -223, 70,  49],
    [81,  -213, 68,  48],
    [84,  -201, 67,  48],
    [86,  -187, 66,  48],
    [88,  -171, 65,  48],
    [92,  -152, 64,  48],
    [99,  -136, 63,  48],
    [107, -118, 62,  48],
    [116, -101, 61,  48],
    [125,  -85, 60,  47],
    [137,  -70, 59,  46],
    [148,  -62, 58,  45],
    [161,  -58, 58,  45],
    [176,  -58, 58,  46],
    [193,  -58, 59,  47],
    [211,  -59, 60,  49],
    [226,  -60, 61,  50],
    [239,  -62, 62,  52],
    [246,  -63, 62,  53],
    [256,  -65, 61,  53],
    [271,  -67, 61,  54],
])
_DIMS = PchipInterpolator(_LAST[:,0],_LAST[:,1:])


def spring(y):
    """The front rolls up before the toe. The heel has a modest lift."""
    return 12.*ramp(y,-157,-238)**2


def lift(y):
    return spring(y)+6.6*ramp(y,-114,-16)


def last(a,z,side):
    """Cross sections of the toe box, waist, heel cup and upper shaft."""
    a,z=np.broadcast_arrays(a,z)
    sn,cs=np.sin(a),np.cos(a)
    front,back,radius=np.moveaxis(_DIMS(z),-1,0)
    y=(back+front)*.5+(front-back)*.5*cs
    sole=ramp(z,136,63)
    # Squared forepart and bias toward the hallux. Draw the leather
    # in under the arch, more on the inside than the outer edge.
    shape=1.-(.455*cs**2+(.18-.062*ramp(y,-174.,-224.))*cs**6)*sole
    breadth=radius+sole*(10.8*bell(y,-162,53)-3.8*bell(y,-27,27)
                         +1.4*bell(y,35,38))
    x=sn*breadth/shape
    x-=5.1*ramp(y,-146,-231)*sole
    x-=2.6*ramp(-sn,.15,.74)*bell(y,-211.,13.)*sole
    x+=4.7*bell(y,-59,32)*ramp(-sn,.1,.96)*sole
    x-=4.1*ramp(z,162,257)
    # A few oblique compression folds where the ankle flexes. No noise.
    crease=(_dart(z,172.+11.*cs+side*4,6.1,2.2)
            +_dart(z,147.-13.*cs-4*side,6.8,2.5)
            +_dart(z,194.-6.*cs+side*5,5.8,1.5))*bell(z,163.,48.)
    crease+=_dart(z,122.+12.*sn,6.,2.1)*lobe(a,2.70,.77)
    crease+=.95*bell(z,135.,24.)*lobe(a,-1.66,.48)
    x+=crease*sn
    y-=crease*cs
    h=z+lift(y)*ramp(z,68,28)
    # The toe cap is neither a sphere nor a straight-edged box.
    h+=1.35*bell(z,85.,8.)*bell(y,-167.,42.)*ramp(-x,-31.,33.)
    h-=1.32*bell(y,-142.-.19*x+side*3.,4.8)*ramp(z,71,89)
    h+=.89*bell(y,-149.-.14*x+side*3.,5.)*ramp(z,71,89)
    return _stack(x,y,h)


def upper(a,z,side):
    """Exterior and unit normal at the same position as a pattern piece."""
    p=last(a,z,side)
    da=last(a+.001,z,side)-last(a-.001,z,side)
    dz=last(a,z+.02,side)-last(a,z-.02,side)
    return p,unit(np.cross(da,dz))


def _upper(p):
    # Open UV cut at the centre back underneath the reinforcement strip.
    n=p.n(84,44,132,28,28)
    m=p.n(73,34,121,24,16)
    a=np.linspace(-PI,PI,n+1)
    z=np.interp(np.linspace(len(_LAST)-1,0,m),np.arange(len(_LAST)),_LAST[:,0])
    body=last(a,z[:,None],p.sign)
    body[:,-1]=body[:,0]
    # The grain runs across the rear opening without a hard shading break.
    v,f=_tube(body[:,:-1])
    normals=vertex_normals(v,f).reshape(m,n,3)
    normals=np.concatenate([normals,normals[:,:1]],axis=1)
    p.add('boot_upper','boots','boot',(*leather(body,fitted=True),normals.reshape(-1,3)))


def _outsole(a,offset):
    base,norm=upper(a,28.,1)
    return base[...,:2]+unit(norm[...,:2])*np.asarray(offset)[...,None]


def _long_cap(n, start, flip):
    """Stitch the two sides of the floor in order so the arch stays raised."""
    left=(-np.arange(n//2+1))%n+start
    right=np.arange(n//2+1)+start
    tris=np.vstack([np.stack([left[:-1],left[1:],right[:-1]],-1)[1:],
                    np.stack([right[:-1],left[1:],right[1:]],-1)[:-1]])
    return tris[:,::-1] if flip else tris


def _recess(y):
    # Separate heel and forefoot blocks, daylight underneath the waist.
    return 13.4*ramp(y,-83.,-64.)*ramp(y,-10.,-26.)+spring(y)


def _sole(p):
    n=p.n(132,80,212,48,32)
    a=np.arange(n)*(2*PI/n)
    rim=[]
    # Rolled leather welt over a thick two-step rubber midsole.
    for width,height in ((.4,29.4),(3.4,29.2),(5.1,27.8),
                         (5.4,25.5),(5.0,23.8),(4.0,23.4)):
        xy=_outsole(a,width)
        rim.append(_stack(*xy.T,height+lift(xy[:,1])))
    p.add('boot_welt','boots','rubber',_tube(np.asarray(rim)))
    edge=_outsole(a,3.65)
    out=_stack(*edge.T,29.3+lift(edge[:,1]))
    p.add('boot_roll','boots','lace',pipe(out,.76,p.n(6,5,7,4,3),True))
    slab=[]
    for width,h in ((3.9,24.),(5.0,22.7),(6.,21.4)):
        xy=_outsole(a,width)
        slab.append(_stack(*xy.T,h+lift(xy[:,1])))
    for width,h in ((6.,8.8),(5.3,7.2),(4.1,6.4)):
        xy=_outsole(a,width)
        slab.append(_stack(*xy.T,h+_recess(xy[:,1])))
    v,f=_tube(np.asarray(slab))
    # The heel cap and toe roll share the exact same outer boundary.
    f=np.vstack([f,_long_cap(n,0,True),_long_cap(n,len(v)-n,False)])
    p.add('boot_sole','tread','sole',(v,f))


def _lug(center, length, depth, angle, side, detailed):
    """A chamfered tread bar, with its lower edges on the ground or toe roll."""
    corners=rounded(length,depth,1.8,2 if detailed else 1)[::-1]
    if not detailed:
        corners=np.array([[-length,-depth],[length,-depth],[length,depth],[-length,depth]])*.5
    c,s=np.cos(angle),np.sin(angle)
    xy=corners @ np.array([[c,s],[-s,c]])
    xy[:,0]*=side
    if side<0:
        xy=xy[::-1]
    levels=[(7.1,1.),(1.2,1.),(0.,.927)] if detailed else [(7.1,1.),(0.,.95)]
    faces=[]
    for h,scale in levels:
        pos=xy*scale+center
        faces.append(_stack(*pos.T,h+spring(pos[:,1])))
    n=len(corners)
    v,f=_tube(np.asarray(faces))
    row=np.arange(n)+len(v)
    top=np.stack([np.full(n,len(v)+2*n),row,np.roll(row,-1)],-1)
    bottom=top[:,::-1].copy()
    bottom[:,2]+=1
    bottom[:,:2]+=n
    v=np.vstack([v,faces[0],faces[-1],np.mean(faces[0],axis=0),np.mean(faces[-1],axis=0)])
    return v,np.vstack([f,top,bottom])


def _tread(p):
    # A slight chevron displaces grit toward the outside. The deep gaps
    # stop the bars bridging the pronounced gap in front of the heel.
    fore=[(-217,33.),(-199,51.),(-181,57.),(-163,60.),(-145,59.),(-127,56.),
          (-109,53.),(-92,49.)]
    heel=[(-2,45.),(14,48.),(30,50.),(46,47.),(62,39.)]
    for rows,angle in ((fore,-.146),(heel,.075)):
        if p.i==4:
            rows=rows[::2]
        for y,w in rows:
            for side in (-1,1):
                centre=(side*(w+3.)*.5-4.*ramp(y,-155,-218),y)
                bar=_lug(centre,w-2.,11.8 if p.i!=4 else 17.,angle,
                         side,p.i in (0,2))
                p.add('boot_lugs','tread','sole',bar)


def _place(parts,sign):
    x0,y0,_=JOINTS['left_foot']
    xt,yt,_=JOINTS['left_toes']
    angle=sign*(np.arctan2(xt-x0,y0-yt)+.027)
    c,s=np.cos(angle),np.sin(angle)
    turn=np.array([[c,s,0.],[-s,c,0.],[0.,0.,1.]])
    for piece in parts:
        piece.vertices=piece.vertices@turn+[sign*x0,y0,0.]
        if piece.normals is not None:
            piece.normals=piece.normals@turn
    return parts


def boots(detail):
    from legs_boot_detail import details
    result=[]
    for sign in SIDES.values():
        p=Pieces(detail,sign)
        _upper(p)
        _sole(p)
        _tread(p)
        details(p)
        result.extend(_place(p.parts(),sign))
    return result
