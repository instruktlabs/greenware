"""Aged waxed duck, cotton binding and ribbed harness tape. Millimetres."""
from zlib import crc32

import numpy as np
from scipy.ndimage import map_coordinates

from hands_leather import _byte, _detail, _smooth
from vest_tools import g


RECIPES={
    'vest':((112,103,83),(154,142,118),.62,1177),
    'lining':((40,38,33),(58,54,45),.84,8784),
    'binding':((79,66,49),(107,91,67),.57,6620),
    'webbing':((117,101,79),(153,134,105),.73,3263),
    'red':((141,48,45),(170,82,71),.72,777),
}


def maps(material,size=512):
    base,bleach,rough,seed=RECIPES[material]
    rng=np.random.default_rng(seed)
    y,x=np.indices((size,size),dtype=np.float32)/size
    def field(cols,rows=None):
        rows=rows or cols
        grid=rng.standard_normal((rows,cols),dtype=np.float32)
        return map_coordinates(grid,[y*rows,x*cols],order=3,mode='grid-wrap')
    coarse=field(6)
    stained=.6*coarse+.43*field(14)+.36*field(29)+.24*field(79)
    slub=field(85,9)
    tooth=field(130,141)
    warp=x+.00065*field(7,13)+.00035*field(13,17)
    fill=y+.00081*field(13,7)+.00025*field(22,9)
    # Basket interlace with alternating raised floats, or crosswise
    # ribs with groups of warp yarn travelling over a thicker pick.
    if material in ('webbing','red'):
        across=np.sin(2*np.pi*warp*114)
        repeat=np.cos(2*np.pi*fill*74)
        over=np.cos(2*np.pi*(warp*38+fill*37))
        relief=.043*repeat+.018*across+.018*over+.021*field(7,82)
        twist=3.8*repeat+2.1*across+1.35*over
    else:
        a,b=(108,118) if material=='vest' else (124,102)
        ca=np.cos(2*np.pi*warp*a)
        cb=np.cos(2*np.pi*fill*b)
        cross=np.sin(np.pi*a*warp)*np.sin(np.pi*b*fill)
        relief=.011*ca+.013*cb+.023*cross+.006*slub
        twist=1.34*ca+1.35*cb+2.32*cross+.64*slub
    abrasion=_smooth((.16+stained*.82+.19*tooth))
    # Wax polishes at crests, then flakes on a few handled areas.
    if material=='vest':
        wax=.64*field(5,3)+.42*field(12)+.17*field(42)
        polished=_smooth(.37+.57*wax)
        relief=relief*(1.-.43*polished)+.026*stained+.021*field(40)+.013*tooth
        fleck=_smooth(.5+1.72*field(160)-1.94)*abrasion
        light=.31*abrasion+.33*fleck
        dye=twist+4.4*stained-6.2*polished+2.9*tooth
        roughness=rough+.08*abrasion-.177*polished+.043*tooth+.04*stained
    else:
        relief+=.009*tooth
        light=.27*abrasion
        dye=twist+3.55*stained+1.83*tooth+1.43*field(51,8)
        roughness=rough+.08*abrasion+.055*tooth
    normal,ao=_detail(relief,128./size)
    c=np.array(base)+light[...,None]*(np.array(bleach)-base)
    albedo=_byte(c+dye[...,None]*np.array([1.,.966,.838]))
    orm=_byte(255.*np.stack((ao,np.clip(roughness,.32,.95),np.zeros_like(ao)),axis=-1))
    return dict(base=albedo,normal=normal,orm=orm,height_mm=relief,tile_mm=128.)


def dress(part):
    x,y,z=part.vertices.T
    a=np.abs(x)
    rng=np.random.default_rng(crc32(part.key.encode()))
    phase=rng.random()*6.28
    # Long wavelength changes are fixed to the actual cut, independent of
    # the weave repeat. Reinforced sections receive fresh wax more often.
    tone=.83+.048*np.sin(z*.041+y*.063+phase)*np.sin(x*.046-y*.023)
    tone+=.031*np.sin(z*.111-x*.086)*np.sin(y*.135-z*.095)
    if part.material=='vest':
        if part.key=='vest_inserts':
            tone-=.103
        tone-=.13*g(z,1198.,28.)+.16*g(a,181.,36.)*g(z,1318.,95.)
        tone+=.12*g(a,98.,46.)*g(z,1432.,70.)+.065*g(z,1238.,15.)
        tone-=.085*g(x,0,86.)*g(z,1339.,74.)
    elif part.material=='webbing':
        tone+=.033*g(z,1530.,48.)-.116*g(z,1203.,50.)
    elif part.material in ('metal','steel','blacksteel'):
        tone-=.22
    elif part.material in ('leather','hide'):
        tone+=.079*np.sin(x*.034)*np.cos(z*.23)
    elif part.material=='thread':
        tone-=.21
    else:
        tone+=.07
    tint=tone[:,None]*np.array([1.,.98,.96])
    if part.colors is not None:
        tint*=part.colors
    part.colors=np.clip(tint,.05,1.)
