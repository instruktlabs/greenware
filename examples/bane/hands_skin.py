"""Limb and body skin, a 128 mm square at rest.

This tile carries only small-scale detail. Local colour belongs to the
underlying anatomy and moves with its vertices. Height is in millimetres.
Colour is sRGB, the normal and occlusion/roughness/metalness maps are linear.
"""
from __future__ import annotations

import numpy as np
from scipy.ndimage import gaussian_filter, map_coordinates
from hands_leather import TILE_MM, _byte, _detail, _smooth


def _follicles(n,rng):
    """Sparse follicle openings with soft rims and a faint pigment halo.

    Vary the local angle of the opening, its depth and the extent of the
    surrounding pigmentation independently. Integrate small spots over a
    texel before quantization so the lower levels retain their mean tone.
    """
    count=17340
    rate=n/TILE_MM
    centres=rng.uniform(0.,n,(count,2))-.5
    azimuth=rng.normal(.2,.55,(count,1))
    stretch=rng.uniform(1.03,1.54,(count,1))
    sigma=(rng.uniform(.043,.108,(count,1))*rate)**2
    depth=rng.uniform(.38,1.,(count,1))
    melanin=rng.power(.48,(count,1))
    result=np.zeros((n,n),np.float32)
    tint=np.zeros_like(result)
    span=max(2,int(np.ceil(.64*rate)))
    dx,dy=np.meshgrid(np.arange(-span,span+1),np.arange(-span,span+1))
    for j in range(0,count,1024):
        ids=slice(j,j+1024)
        p=centres[ids]
        x=np.rint(p[:,0,None]).astype(int)+dx.ravel()
        y=np.rint(p[:,1,None]).astype(int)+dy.ravel()
        u=x-p[:,0,None]
        v=y-p[:,1,None]
        c,s=np.cos(azimuth[ids]),np.sin(azimuth[ids])
        r2=((c*u+s*v)/stretch[ids])**2+(c*v-s*u)**2
        core=sigma[ids]
        def spot(width):
            blur=width+1./12.
            return (width/blur)*np.exp(-.5*r2/blur)
        pit=spot(core)
        surround=spot(4.1*core)
        # Profile falls near the follicle and rises fractionally at its mouth.
        ij=(y%n,x%n)
        np.add.at(result,ij,(1.21*pit-.21*surround)*depth[ids])
        np.maximum.at(tint,ij,.31*pit+.84*surround*melanin[ids])
    return result,tint


def skin_maps(size=1024,seed=311):
    """Generate a seamless skin tile from a fixed physical recipe."""
    n=int(size)
    if not (128<=n<=4096 and n==size):
        raise ValueError("Skin maps use integer sizes between 128 and 4096")
    rng=np.random.default_rng(seed)
    uv=(np.arange(n,dtype=np.float32)+.5)/n
    y,x=np.meshgrid(uv,uv,indexing='ij')
    pitch=TILE_MM/n

    def field(cols,rows=None,u=x,v=y):
        rows=cols if rows is None else rows
        g=rng.standard_normal((rows,cols),dtype=np.float32)
        return map_coordinates(g,[rows*v,cols*u],mode='grid-wrap',order=3)

    # Broad shifts are slight so the anatomy, rather than a repeating dark
    # mark, supplies the recognizable patterns at ordinary viewing distances.
    warmth=.46*field(12,17)+.35*field(28)+.22*field(59,47)+.13*field(122)
    pigment=.46*field(19)+.39*field(46)+.28*field(98,112)+.23*field(251)
    texture=field(303,288)
    dilation=_smooth(.53+.39*field(27,22)+.24*field(111))
    pore,halo=_follicles(n,rng)

    # Broken fine furrows cross at changing angles. Deform each family of
    # short lines in the same skin tension field to preserve local alignment.
    u=x+(.19*field(24,16)+.031*field(131))/TILE_MM
    v=y+(.25*field(21,25)+.043*field(124))/TILE_MM
    def grooves(cols,rows,u,v):
        valley=field(cols,rows,u,v)
        strength=_smooth(.44+.52*field(68,83,u,v))
        return strength*np.exp(-(valley/.151)**2)
    # Integer shears preserve periodicity at both boundaries of the tile.
    primary=grooves(48,126,u,v)
    second=grooves(79,103,v,u+v)
    cross=grooves(114,52,u-v,v)
    lines=primary+.71*second+.48*cross
    # The mapped surface supplies a small normal perturbation. No part of
    # this signal uses a camera, a light direction or the visibility map.
    relief=(.008*field(71,88)+.0041*field(155,186)+.0028*texture
            -.031*lines*(.55+.45*dilation)-.059*pore)
    h=gaussian_filter(relief,.042/pitch,mode='wrap')
    h-=h.mean()
    normal,ao=_detail(h,pitch)

    # Slightly flushed microvascular zones and denser local pigmentation
    # vary in different colour directions, both around the shared swatch.
    tint=-3.7*pigment-14.2*halo-.95*texture
    red=tint+.92*warmth
    green=tint*1.06-3.12*warmth
    blue=tint*.95-1.93*warmth
    shift=np.stack((red,green,blue),axis=-1)
    base=_byte(shift-shift.mean(axis=(0,1),dtype=np.float64)+[196.,139.,114.])
    rough=.046*lines+.073*pore+.028*field(24,15)+.031*field(114)+.015*texture-.037*dilation
    rough=np.clip(.51+rough-rough.mean(),.34,.72)
    orm=_byte(255.*np.stack((ao,rough,np.zeros_like(h)),axis=-1))
    return dict(base=base,normal=normal,orm=orm,height_mm=h,tile_mm=TILE_MM)


def material_kwargs(size=512,seed=311):
    """Base and metallic-roughness channels supported by the current author."""
    maps=skin_maps(size,seed)
    return dict(base_color='#ffffff',metallic=0.,roughness=1.,
                base_map=maps['base'],mr_map=maps['orm'])


def nail_maps(size=128,seed=457):
    """16 mm of short, unpolished nail. The growth direction is +V."""
    n=int(size)
    if not (32<=n<=2048 and n==size):
        raise ValueError("Nail maps use integer sizes between 32 and 2048")
    rng=np.random.default_rng(seed)
    uv=(np.arange(n,dtype=np.float32)+.5)/n
    y,x=np.meshgrid(uv,uv,indexing='ij')
    def field(columns,rows,u=x):
        g=rng.standard_normal((rows,columns),dtype=np.float32)
        return map_coordinates(g,[rows*y,columns*u],mode='grid-wrap',order=3)
    u=x+.0025*field(3,3)+.0009*field(16,7)
    ridge=.66*field(42,3,u)+.42*field(94,6,u)
    growth=.6*field(7,4)+.28*field(9,13)
    tooth=field(81,72)
    rough=np.clip(.432+.041*ridge+.043*growth+.022*tooth,.32,.62)
    tint=3.56*ridge+3.1*growth+.97*tooth
    base=_byte(tint[...,None]*np.array([.75,.91,1.])+[220.,172.,155.])
    h=.006*ridge+.003*tooth
    h-=h.mean()
    normal,ao=_detail(h,16./n)
    orm=_byte(255.*np.stack((ao,rough,np.zeros_like(h)),axis=-1))
    return dict(base=base,normal=normal,orm=orm,height_mm=h,tile_mm=16.)


def nail_kwargs(size=128,seed=457):
    maps=nail_maps(size,seed)
    return dict(base_color='#ffffff',metallic=0.,roughness=1.,
                base_map=maps['base'],mr_map=maps['orm'])
