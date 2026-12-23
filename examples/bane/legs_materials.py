"""Cloth, cord and rubber recipes for the lower wardrobe.

One unit of U and V covers 128 millimetres of rest surface. All scalar
fields are periodic. The garment carries wear in its rest-position vertex
colours. These maps contribute the material structure beneath that wear.
"""
from __future__ import annotations

import numpy as np
from scipy.ndimage import map_coordinates

from hands_leather import TILE_MM, _byte, _detail, _smooth


# Faded dye or rubber, exposed thread or ground dust, mean roughness, seed.
RECIPES={
    'trousers': ((67,65,65),(86,82,77),.815,389),
    'pocket': ((72,70,68),(92,88,82),.824,137),
    'knee': ((60,59,59),(83,78,72),.642,746),
    'sole': ((43,41,39),(60,58,55),.840,290),
    'lace': ((61,58,55),(78,74,68),.794,643),
    'compression': ((67,64,64),(77,73,71),.738,812),
}


class Swatch:
    def __init__(self,n,seed):
        self.n=n
        p=(np.arange(n,dtype=np.float32)+.5)/n
        self.x,self.y=p[None,:],p[:,None]
        self.rng=np.random.default_rng(seed)

    def field(self,nx,ny=None,*,order=3):
        """Smooth repeat, in thread counts rather than pixels."""
        if ny is None:
            ny=nx
        knots=self.rng.standard_normal((ny,nx),dtype=np.float32)
        coords=np.broadcast_arrays(self.y*ny,self.x*nx)
        return map_coordinates(knots,coords,order=order,mode='grid-wrap')


def _cloth(s,name):
    x,y=s.x,s.y
    twopi=np.float32(2.*np.pi)
    # Two up, two down. The crossing changes by one thread every row.
    # All counts are divisible by four so the diagonal repeat closes.
    nx,ny=(168,148) if name=='trousers' else (164,144)
    clean=name=='compression'
    if clean:
        nx,ny=192,172
    dye=s.field(4,6)
    lighter=s.field(13,17)
    shrink=s.field(24,28)
    fuzz=s.field(224,218,order=1)
    warp=x*nx+.11*s.field(6,7)+.023*shrink
    weft=y*ny+.13*s.field(9,8)-.031*shrink
    direction=1 if name=='pocket' else -1
    turn=np.cos((warp+direction*weft)*(.25*twopi))
    over=.5+.5*np.tanh(turn*2.7)
    # Suppress unresolved yarn at the small preview levels.
    strength=float(_smooth((s.n-1.55*nx)/(.95*nx)))
    high=np.cos(twopi*warp)*over+np.cos(twopi*weft)*(1.-over)
    crossing=high*strength+.245*turn
    # Small variations along the yarn are carried through multiple floats.
    fibres=s.field(nx,17)*over+s.field(13,ny)*(1.-over)
    rubbed=s.field(46,36)+.45*lighter+.39*dye
    fleck=_smooth((rubbed-.35)*.7)*_smooth(.39+.67*fibres+.25*fuzz)
    exposed=.18*fleck+.06*_smooth(.55*dye+.41*lighter)
    relief=.026*crossing+.006*fibres+.0095*shrink+.006*fuzz+.012*lighter
    pigment=1.2*dye+1.07*lighter+.86*shrink+2.65*fibres+2.34*fuzz+1.75*crossing
    tooth=.014*lighter+.018*shrink+.031*fuzz-.026*high*strength-.086*exposed
    if clean:
        relief*=.65
        pigment*=.46
        exposed*=.25
    return relief,pigment,exposed,tooth


def _moulded(s,name):
    # The sole is a coarse particulate compound. The pad has a finer grain
    # and a polished skin that wears away in small islands.
    sole=name=='sole'
    broad=s.field(7,9)
    bloom=s.field(32,27)
    chips=s.field(112 if sole else 143,99 if sole else 146)
    grain=s.field(243,217,order=1)
    pinholes=_smooth((-grain-1.02)*1.8)
    granules=_smooth((chips-.29)*.79)
    rubbed=_smooth(.12+.47*broad+.25*bloom+.13*chips)
    # Broken scratches following two biased directions. Integer frequencies
    # and a smooth phase perturbation avoid tile boundaries.
    scratch=np.zeros_like(broad)
    for i,j in ((49,-31),(19,66)):
        path=np.sin(np.pi*(i*s.x+j*s.y+.055*bloom+.024*chips))
        scratch+=np.exp(-42.*path*path)*_smooth(.98*s.field(18,29)-.47)
    relief=(.023*chips+.012*grain-.05*pinholes+.035*granules-.051*scratch
            +.014*bloom)*(.90 if sole else .64)
    pigment=1.16*broad+1.25*bloom+1.55*grain+2.7*chips-5.1*pinholes
    exposed=.16*rubbed+.16*granules*rubbed+.39*scratch
    tooth=.025*chips+.026*grain+.092*pinholes+.069*scratch+.026*bloom
    if sole:
        tooth+=.013*rubbed
    else:
        tooth-=.09*rubbed
    return relief,pigment,exposed,tooth


def _braid(s):
    # Counter-wound strands. U crosses the cord and V follows its lay.
    fleck=s.field(166,202,order=1)
    pale=s.field(12,23)
    bend=s.field(26,12)
    along=90.*s.y+.041*bend
    across=116.*s.x+.049*pale
    phase=np.float32(2.*np.pi)
    over=.5+.5*np.tanh(2.5*np.sin(.5*phase*across))
    ridges=np.cos(phase*(along+across))*over+np.cos(phase*(along-across))*(1.-over)
    ridges*=float(_smooth((s.n-196.)/164.))
    relief=.044*ridges+.012*fleck+.008*bend
    colour=3.8*pale+2.5*fleck+1.3*bend+2.25*ridges
    exposed=.24*_smooth(.5*fleck+.37*pale+.18*bend)
    tooth=.027*fleck+.015*bend-.05*exposed
    return relief,colour,exposed,tooth


def maps(name,size=512):
    """Return sRGB base, tangent normal, linear ORM and signed height in mm."""
    base,worn,rough,seed=RECIPES[name]
    n=int(size)
    if n<2 or n!=size:
        raise ValueError('A texture size must be an integer of at least two texels.')
    swatch=Swatch(n,seed)
    if name in ('trousers','pocket','compression'):
        field=_cloth(swatch,name)
    elif name=='lace':
        field=_braid(swatch)
    else:
        field=_moulded(swatch,name)
    relief,dye,exposed,tooth=field
    height=np.asarray(relief-relief.mean(),dtype=np.float32)
    normal,visibility=_detail(height,TILE_MM/n)
    pigment=np.asarray(base,np.float32)
    rubbed=np.asarray(worn,np.float32)
    value=pigment+exposed[...,None]*(rubbed-pigment)
    albedo=_byte(value+dye[...,None]*np.array([1.,.97,.94],dtype=np.float32))
    roughness=np.clip(rough+tooth,.39,.96)
    packed=_byte(255.*np.stack([visibility,roughness,np.zeros_like(height)],axis=-1))
    return dict(base=albedo,normal=normal,orm=packed,height_mm=height,tile_mm=TILE_MM)
