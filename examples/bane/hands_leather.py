"""Repeatable dressed leather for the local Bane study.

UV extent 1 by 1 represents a square 128 mm swatch. Material coordinates
follow the hide. Do not use a generated packing atlas for this material.
Use part colours for local contact wear, hand polishing and edge abrasion.

leather_maps() returns sRGB base, linear RGB normal, linear ORM packed as
occlusion, roughness, metalness, signed height_mm and tile_mm. The normal
map points along increasing mesh U and V. No direction of light enters base.
material_kwargs() supplies only the channels accepted by Asset.material.
"""
from __future__ import annotations
from functools import lru_cache
import numpy as np
from scipy.ndimage import gaussian_filter, map_coordinates
from scipy.spatial import cKDTree

TILE_MM=128.
# Dyed hide, colour exposed by rubbing, roughness, grain depth, broken finish.
RECIPES={
    'bracer':  ((83,59,49),(115,87,69),.490,1.00,.75),
    'leather': ((92,69,55),(133,99,75),.460,.84,.79),
    'hide':    ((64,45,36),(101,74,54),.570,1.12,.66),
    'boot':    ((48,41,36),(91,73,57),.485,.88,.86),
    'belt':    ((65,49,37),(104,78,54),.520,.95,.70),
}
# Cut panels on different biases and from different places in the hide.
# Offsets in mm keep the same dyed features across different resolutions.
_CUT={'bracer':(0,0,0),'leather':(1,63,36),'hide':(3,18,83),
      'boot':(2,55,91),'belt':(1,37,15)}


def _smooth(t):
    t=np.clip(t,0.,1.)
    return t*t*(3.-2.*t)


def _byte(t):
    return np.rint(np.clip(t,0.,255.)).astype(np.uint8)


def _pores(rng,n):
    """Small interrupted follicle groups, sampled at fractional texels."""
    total=13600
    a=rng.uniform(-.3,.8,size=total)
    r=rng.uniform(.18,.48,size=total)
    xy=rng.uniform(0.,TILE_MM,size=(total,2))
    paired=rng.random(total)>.57
    xy=np.vstack((xy,xy[paired]+r[paired,None]*np.c_[np.cos(a[paired]),np.sin(a[paired])]))
    xy*=n/TILE_MM
    xy-=.5
    sd=rng.uniform(.055,.136,size=(len(xy),1))*n/TILE_MM
    opacity=rng.uniform(.4,1.,(len(xy),1))
    span=max(2,int(np.ceil(.30*n/TILE_MM)))
    offsets=np.arange(-span,span+1)
    xx,yy=np.meshgrid(offsets,offsets)
    out=np.zeros((n,n),np.float32)
    # A bounded batch keeps close-up swatches from making a large scratch array.
    for i in range(0,len(xy),2048):
        part=slice(i,i+2048)
        p=xy[part]
        x=np.rint(p[:,0,None]).astype(int)+xx.ravel()
        y=np.rint(p[:,1,None]).astype(int)+yy.ravel()
        dx,dy=x-p[:,0,None],y-p[:,1,None]
        dist=(dx+.28*dy)**2+1.35*dy**2
        blur=sd[part]**2+.105
        level=opacity[part]*(sd[part]**2/blur)*np.exp(-.5*dist/blur)
        np.maximum.at(out,(y%n,x%n),level)
    return out


@lru_cache(maxsize=3)
def _field(n,seed):
    """Periodic relief components shared by variants of the same cut."""
    if not (128<=n<=4096):
        raise ValueError("Leather maps are sampled between 128 and 4096 pixels")
    rng=np.random.default_rng(seed)
    uv=(np.arange(n,dtype=np.float32)+.5)/n
    y,x=np.meshgrid(uv,uv,indexing='ij')

    def field(cols,rows=None):
        # Independent lattice values provide continuous wrapped derivatives.
        rows=cols if rows is None else rows
        grid=rng.standard_normal((rows,cols),dtype=np.float32)
        return map_coordinates(grid,[y*rows,x*cols],mode='grid-wrap',order=3)

    # Large dressing variation lies across the hide. Its direction guides
    # the much finer joint lines of the pebbling and scattered compression.
    dye=field(4,6)*.65+field(11,9)*.48+field(27)*.31
    pressure=field(6,4)*.76+field(16,24)*.42+field(46)*.2
    patch=field(36,29)
    strain=field(13,6)+.44*field(22,10)+.105*field(41,26)
    u=x*TILE_MM+1.26*field(11,9)+.38*field(44,37)+.086*field(112)
    v=y*TILE_MM+1.49*field(7,13)+.29*field(35,49)+.070*field(143)

    def pebbling(count,aspect):
        # A warped irregular cell network. Open sections of the network
        # soften into unbroken skin on polished areas of a panel.
        period=np.array([TILE_MM,TILE_MM*aspect])
        pts=rng.uniform(0.,1.,(count,2))*period
        tree=cKDTree(pts,boxsize=period)
        core=np.empty_like(x)
        joint=np.empty_like(x)
        pitch=np.sqrt(np.prod(period)/count)
        for begin in range(0,n,128):
            rows=slice(begin,begin+128)
            at=np.stack((u[rows],v[rows]*aspect),axis=2)
            d=tree.query(at,k=2)[0]/pitch
            core[rows]=np.exp(-.84*d[...,0]**2)
            joint[rows]=np.exp(-((d[...,1]-d[...,0])/.139)**2)
        return core,joint

    broad,crease=pebbling(5550,1.27)
    grain,breaks=pebbling(35800,1.08)
    scuff=field(114,78)
    pores=_pores(rng,n)
    # Local strains open a few long, shallow compression lines across the
    # short grain. Blend two frequencies so the grain changes with dressing.
    broken=_smooth(.53+.48*patch+.30*pressure)
    mark=np.exp(-((strain+.029*scuff)/.039)**2)*_smooth(.26+.65*pressure-.12*patch)
    veins=crease*(.25+.75*broken)
    fine=breaks*(.42+.43*_smooth(.45+.65*scuff))
    fleck=field(310,280)
    relief=(.087*(broad-.80)-.045*veins+.032*(grain-.80)-.026*fine
            -.085*pores-.041*mark+.008*fleck+.005*scuff+.024*patch)
    relief=gaussian_filter(relief,.048*n/TILE_MM,mode='wrap')
    relief-=relief.mean()
    buff=_smooth(.23+.43*pressure+.25*patch+.22*(broad-.65)+.16*fleck)
    rubbed=_smooth((buff-.62)*1.50)*_smooth(.63+.26*scuff+.4*grain-.26*fine)
    # Darker dye at open creases is physical pigment, independent of AO.
    tint=(5.5*dye+2.8*patch+2.8*fleck+1.9*scuff
          +9.*(broad-.76)+4.9*(grain-.76)-9.*veins-6.3*fine-13.4*pores-6.2*mark)
    tooth=(.052*patch+.043*scuff+.038*fleck+.126*veins+.069*fine+.13*pores+.096*mark
           -.107*buff+.019*dye)
    return tuple(np.asarray(a,dtype=np.float32) for a in (relief,tint,rubbed,tooth))


def _visibility(h,spacing):
    """A local height-field estimate of hemispherical visibility, linear."""
    a=np.zeros_like(h)
    distances=sorted(set(max(1,round(mm/spacing)) for mm in (.125,.35,1.,2.5)))
    for y,x in ((1,0),(1,1),(0,1),(-1,1),(-1,0),(-1,-1),(0,-1),(1,-1)):
        slope=np.zeros_like(h)
        for step in distances:
            delta=np.roll(h,(y*step,x*step),(0,1))-h
            slope=np.maximum(slope,delta/(step*spacing*float(np.hypot(y,x))))
        a+=1./(1.+slope*slope)
    return a*.125


def _detail(h,spacing):
    """Tangent space relief and microsurface visibility for a periodic height tile."""
    du=(np.roll(h,1,1)-np.roll(h,-1,1))/(2.*spacing)
    dv=(np.roll(h,1,0)-np.roll(h,-1,0))/(2.*spacing)
    inv=1./np.sqrt(1.+du*du+dv*dv)
    normal=_byte(127.5*(1.+np.stack((du*inv,dv*inv,inv),axis=-1)))
    ao=_visibility(h,spacing)
    return normal,ao


def leather_maps(size=1024,seed=271,hide='bracer'):
    """Generate all five outputs locally, with no I/O, from the named recipe."""
    base,edge,rough,depth,wear=RECIPES[hide]
    turn,dx,dy=_CUT[hide]
    shift=tuple(round(k*size/TILE_MM) for k in (dy,dx))
    height,tint,rubbed,tooth=(np.roll(np.rot90(channel,turn),shift,(0,1))
                              for channel in _field(int(size),int(seed)))
    h=height*depth
    normal,ao=_detail(h,TILE_MM/size)
    base=np.asarray(base,dtype=np.float32)
    edge=np.asarray(edge,dtype=np.float32)
    contrast=(.68 if hide in ('belt','boot') else 1.)
    albedo=_byte(base+contrast*tint[...,None]*np.array([1.,.91,.78],dtype=np.float32)
                 +wear*rubbed[...,None]*(edge-base))
    mr=_byte(255.*np.stack((ao,np.clip(rough+tooth,.24,.78),np.zeros_like(h)),axis=-1))
    return dict(base=albedo,normal=normal,orm=mr,height_mm=h,tile_mm=TILE_MM)


def material_kwargs(hide='bracer',size=512,seed=271):
    """Maps and factors consumed by the current Greenware material author."""
    maps=leather_maps(size=size,seed=seed,hide=hide)
    return dict(base_color='#ffffff',metallic=0.,roughness=1.,
                base_map=maps['base'],mr_map=maps['orm'])
