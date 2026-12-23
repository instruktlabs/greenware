"""Scalp, face, ear and neck atlas in the portrait program's frame.

All measurements, including the surface relief, are millimetres. The first
image row is the base of the neck. The nape wraps in U. Duplicate the end
values in a vertical gutter to protect the neck and crown at coarse mips.
The relief contains fine skin structure only. Large folds, the eyes,
features of the ear and the outer brow fibres belong to the mesh.
"""
from dataclasses import replace

import numpy as np
from scipy.ndimage import gaussian_filter, map_coordinates

from portrait_eyes import brow_paths, margin
from portrait_planes import ARC, R, brow_line, corrugator, forehead, g, ramp, scar_on_chart, temple, width, x_to_u


GUTTER = 1./128.
# Stretch the final section of the head chart along its meridian distance.
# Move the crown onto a tangent plane before the longitude lines converge.
CAP = 36.
SPAN = np.array([2.*ARC,(264.+CAP)/(1.-2.*GUTTER)],np.float32)
COMPLEXION = np.array([196.,139.,114.],np.float32)
CAP_JOIN = 1849.
CAP_FRACTION = 12./64.
CAP_MM = 128.
CAP_ASPECT = 1.13
BODY_FRACTION = 1.-CAP_FRACTION-2.*GUTTER


def _unroll(z):
    """Forward projection of a meridian station to its chart distance."""
    q = np.sqrt(np.clip((1868.-z)/CAP,0.,1.))
    return z+CAP*(1.-q)**2


def _parallel(v):
    """Recover physical height from a row in the unfolded chart."""
    q = np.clip((1868.+CAP-v)/(2.*CAP),0.,1.)
    return v-CAP*(1.-q)**2


def _disk(u,z):
    radius = width(z)
    return radius*np.sin(u/R),-CAP_ASPECT*radius*np.cos(u/R)


def _atlas(p):
    """Duplicate just the boundary of the cap. Preserve skin and vertex order."""
    z = 1604.+264.*p.uv[:,1]
    f = p.faces.copy()
    top = np.all(z[f]>=CAP_JOIN,axis=1)
    rim = np.intersect1d(f[top],f[~top])
    lookup = np.arange(len(z))
    lookup[rim] = len(z)+np.arange(len(rim))
    f[top] = lookup[f[top]]
    ids = np.r_[np.arange(len(z)),rim]
    uv = p.uv[ids].copy()
    uv[:,0] = GUTTER+uv[:,0]*BODY_FRACTION
    uv[:,1] = GUTTER+(_unroll(z[ids])-1604.)/SPAN[1]
    k = np.unique(f[top])
    x,y = _disk((p.uv[ids[k],0]-.5)*2.*ARC,z[ids[k]])
    uv[k,0] = 1.-.5*CAP_FRACTION+x*CAP_FRACTION/CAP_MM
    uv[k,1] = .5+y*2.*CAP_FRACTION/CAP_MM
    return replace(p,vertices=p.vertices[ids],faces=f,normals=p.normals[ids],
                   colors=p.colors[ids],weights={k:v[ids] for k,v in p.weights.items()},
                   uv=uv,material="face_skin")


def prepare(parts):
    """Assign the portrait slots without changing the untextured study."""
    result = []
    for p in parts:
        if p.key == "face_skin" and p.material == "skin":
            p = _atlas(p)
        elif p.group == "face" and p.material in ("iris","sclera"):
            p = replace(p,colors=None)
        result.append(p)
    return result


def _byte(a):
    return np.clip(np.rint(a),0.,255.).astype(np.uint8)


def _splat(image,x,y,value):
    """Area splats at floating point texel centres. U wraps around the nape."""
    h,w = image.shape
    u,v = np.floor(x).astype(int),np.floor(y).astype(int)
    dx,dy = x-u,y-v
    for i,a in ((0,1.-dx),(1,dx)):
        for j,b in ((0,1.-dy),(1,dy)):
            np.add.at(image,(np.clip(v+j,0,h-1),(u+i)%w),value*a*b)


def _spots(shape,rng,density,sigma):
    """Sample physical centres before choosing a pixel grid or a mip."""
    h,w = shape
    sx,sy = np.array([w,h])/SPAN
    n = int(np.prod(SPAN)*density)
    image = np.zeros(shape,np.float32)
    x,y,k = rng.random((3,n),dtype=np.float32)
    _splat(image,x*w-.5,y*h-.5,(.33+.72*k)*(2.*np.pi*sx*sy*sigma**2))
    return gaussian_filter(image,(max(.22,sigma*sy),max(.22,sigma*sx)),
                           mode=("nearest","wrap"))


def _brow_roots(shape):
    """Short down beneath the longer strands. Coverage integrates along the arc."""
    h,w = shape
    sx,sy = np.array([w,h])/SPAN
    image = np.zeros(shape,np.float32)
    for side in (-1,1):
        x,z,_,shade = brow_paths(side,612,81,seed=397)
        u = x_to_u(side*x,z)
        delta = np.hypot(np.gradient(u,axis=1),np.gradient(z,axis=1))
        a = np.linspace(0.,1.,x.shape[1])
        weight = (.155-.072*a*a)*(.89+.29*shade)*delta*sx*sy
        _splat(image,(u+ARC)*sx-.5,(z-1604.)*sy+h*GUTTER-.5,weight)
    amount = gaussian_filter(image,(.064*sy,.064*sx))
    return 1.-np.exp(-amount)


def _field(rng,mm,stretch=1.):
    """Colour changes over a characteristic distance in chart space."""
    w,h = np.maximum(4,np.rint(SPAN/[mm,mm*stretch])).astype(int)
    return rng.standard_normal((h,w),dtype=np.float32)


def _sample(field,uu,vv):
    h,w = field.shape
    y,x = np.broadcast_arrays(vv*h-.5,uu*w-.5)
    return map_coordinates(field,(y,x),order=3,mode="grid-wrap",prefilter=False)*1.97


def _crown(u,z,fields,grains,sources,dots):
    """Continue the same procedural fields across the disk boundary."""
    if z.max()<=1830.:
        return
    start = int(np.searchsorted(z[:,0],1830.))
    q = z[start:]
    blend = ramp(q,1830.,CAP_JOIN-2.)
    x,y = _disk(u,q)
    sampled,grit = _planar(x,y,sources,dots)
    for i,sample in enumerate(sampled):
        fields[i][start:] = (1.-blend)*fields[i][start:]+blend*sample
    for i,sample in enumerate(grit):
        grains[i] = grains[i].copy()
        grains[i][start:] = (1.-blend)*grains[i][start:]+blend*sample


def _planar(x,y,sources,dots):
    pu = .34+x/SPAN[0]
    pv = .55+y/SPAN[1]
    sampled = [_sample(source,pu,pv) for source in sources]
    grit = []
    for source in dots:
        h,w = source.shape
        sample = map_coordinates(source,(pv*h-.5,pu*w-.5),order=1,mode="grid-wrap")
        grit.append(sample)
    return sampled,grit


def _creased(u,x,z,s,front,broken):
    """Short tension lines continue the forms already sculpted in the face."""
    a = np.abs(x)
    depth = np.zeros_like(x)
    # Frontalis and the more vertical pull at the inner brow.
    for line,amplitude in forehead(x,z):
        line += .081*broken
        depth += .23*amplitude*(g(line,.31)-.31*g(line-.54,.40))
        thread = line+1.47+.16*np.sin(x*.78)+.42*s
        depth += .068*amplitude*g(thread,.22)*g(a-42.-.71*line,8.)
    depth += .087*g(a-3.5-.20*(z-1776.)+.065*broken,.39)*g(z-1780.,9.)
    cut,fall,side,side_fall = corrugator(x,z)
    depth += .14*g(cut+.077*broken,.49)*fall + .072*g(side+.09*broken,.32)*side_fall
    # The longer skin folds at the temples have shorter branches.
    for slope,level,peak in ((.34,1758.,.068),(.11,1756.,.082),(-.27,1754.7,.069)):
        mark = z-level-slope*(a-52.)-.27*s+.32*np.sin(a*.63)+.07*broken
        fork = mark-1.56-.21*np.sin(z*1.3)+.12*(a-56.)
        depth += peak*g(a-56.,9.36)*(g(mark,.26)+.55*g(fork,.22))
    for level,span,h in ((1748.,11.,.053),(1745.,12.,.061),(1741.8,10.,.029)):
        fold = z-level-.013*(a-34.)**2-.2*s-.26*np.sin(a*.79+level)+.067*broken
        depth += h*g(fold,.28)*g(a-39.-2.1*s,span)
    line = a-(23.7+.54*(1703.-z)-.0054*(1703.-z)**2+.34*s)
    depth += .033*g(line+.15*broken,.61)*g(z-1694.,22.)
    depth *= front
    return depth*np.clip(.91+.22*broken,.37,1.3)


def _surface(u,z,fields,grains):
    a,s = np.abs(u),np.sign(u)
    x = width(z).astype(np.float32)*np.sin(u/R)
    b = np.abs(x)
    front = ramp(a,124.,82.)
    flush,pigment,mottle,grain,folds,fine = fields
    pores,follicles,freckles,roots = grains
    # Cool cast of shaved scalp, less dense at the frontal hairline.
    edge = np.interp(a,[0.,24.,50.,65.,88.,107.,126.,149.,169.,190.,223.,264.],
                     [1835.,1840.,1846.,1836.,1797.,1779.,1772.,1767.,1742.,1714.,1698.,1691.]
                     ).astype(np.float32)
    bald = ramp(z,1780.,1823.)*ramp(a,116.,53.)
    growth = ramp(z+3.4*flush+2.3*mottle,edge-16.,edge+10.)*(.42+.58*ramp(a,49.,114.))
    growth *= 1.-.49*ramp(z,1824.,1868.)
    cap = ramp(z,1842.,1864.)
    growth = growth*(1.-cap)+.29*cap
    bald = bald*(1.-cap)+.75*cap
    # Coarser follicle distribution at the jaw and the moustache.
    whiskers = ramp(a,128.,81.)*ramp(z,1614.,1649.)*ramp(z,1697.,1652.)
    whiskers += (.76*g(a-63.,36.)*g(z-1678.,27.)+.8*g(a,22.)*g(z-1693.,6.))
    lips = g(a,31.)*g(z-1679.,9.)
    whiskers = np.clip(whiskers-1.21*lips,0.,1.)
    # Differential hemoglobin and pigment. No directional lighting in any map.
    cheek = g(b-49.,23.)*g(z-1726.-.36*(b-43.),19.)*front
    nose = g(b,19.)*g(z-1717.,29.)*front
    ear = g(a-143.,11.)*g(z-1735.,24.)
    orbit = g(b-34.,20.)*g(z-1756.,12.)*front
    rim = g(b-34.,16.)*g(z-1757.3+.046*(b-34.),6.)*front
    duct = g(b-19.,6.)*g(z-1757.,4.1)*front
    trough = g(b-33.,13.)*g(z-1746.6-.017*(b-34.)**2-.35*s,5.8)*front
    # Thin skin at the upper tarsal plate and the root of the lashes.
    # Match both to the deformed lid instead of making a symmetric ring.
    medial = np.clip((b-34.)/14.82,-1.,1.)
    upper = np.sqrt(1.-medial*medial)
    _,lid = margin(medial,upper,s)
    _,lower_lid = margin(medial,-upper,s)
    fringe = ramp(b,18.,23.)*ramp(b,51.,47.)*front
    tarsus = g(z-lid-1.34,2.61)*fringe
    root = g(z-lid-.27,.69)*fringe
    brow = g(z-brow_line(b,s)+.35,3.82)*g(b-30.,24.)*ramp(b,11.,18.)*front
    vein = temple(u,z,.58,.18*mottle)
    # Broken healed lines seen on the more exposed side of the scalp.
    healed = g(a-136.+.64*(z-1814.)-.82*np.sin(z*.39)-.13*mottle,.92)*g(z-1814.,11.)
    healed += .67*g(z-1816.-.35*(a-137.)+.39*np.sin(u*.57),.77)*g(a-138.,9.)
    healed *= (.68-.44*s)*np.clip(.92+.18*grain,.63,1.12)
    scar,_,scar_detail = scar_on_chart(x,24.*(a>224.),z)
    scar *= np.clip(.95+.13*mottle+.12*grain,.56,1.16)
    crease = _creased(u,x,z,s,front,folds)
    # Fine skin puckers gather under the lid margin. The fine verticals
    # interrupt the curved line of compression at the orbital rim.
    outer = ramp(b,28.,48.)*fringe
    pressure = z-lower_lid+3.16-.23*s+.24*np.sin(x*.91)+.08*mottle
    crease += .073*g(pressure,.27)*g(b-36.-s,10.9)*fringe
    puckers = .51*np.sin(3.16*x+.73*z+.21*mottle)+.28*np.sin(4.92*x+.22*z)
    crease += .046*puckers*g(pressure,.98)*outer
    crease += .053*g(z-lid-2.41+.08*mottle,.26)*fringe*g(b-32.,11.)
    # Very fine pore dimples fade on the thin eyelid and lip surfaces.
    pore = np.minimum(1.,pores)*(.87+.58*(cheek+nose)-.52*rim-.36*lips)
    pore *= 1.-.59*scar
    stubble = np.minimum(1.,follicles)*(growth+.74*whiskers)
    spots = np.minimum(1.,freckles)*(.31+.37*cheek+.43*bald+.49*growth)
    blood = cheek+.77*nose+.8*ear+.22*flush+.11*mottle
    grain_shift = 2.2*grain+1.9*fine
    tone = 4.94*pigment+3.66*mottle+grain_shift-28.*pore-42.*spots
    tone += 12.3*healed-76.*stubble
    tone -= (4.9+3.7*orbit)*(front*(1.-cap)+.45*cap)*ramp(z,1669.,1742.)
    # Low contrast pigment in the deeper, older compression folds.
    tone -= 52.*np.maximum(0.,crease)
    # Colour change across the thin orbital skin includes a purplish lower rim.
    red = tone+7.4*blood+2.7*bald-16.1*growth-9.*whiskers-8.9*vein
    green = tone-7.4*blood+5.2*bald-6.7*growth-3.85*whiskers-2.3*vein
    blue = tone*.86-4.8*blood+6.1*bald+2.6*growth+1.7*whiskers
    red -= 11.*orbit+12.*rim+10.*trough+5.*duct+15.*tarsus+35.*root
    green -= 19.*orbit+16.*rim+9.*trough+14.*duct+16.*tarsus+28.*root
    blue -= 13.*orbit+13.*rim+3.75*trough+8.*duct+10.*tarsus+22.*root
    neck = ramp(z,1604.,1616.)
    base = COMPLEXION+np.stack((red,green,blue),axis=-1)*neck[...,None]
    base += (scar*neck)[...,None]*[15.4,-4.6,-2.7]
    dense = np.minimum(.93,.36*brow+.78*roots)
    base += (np.array([58.,40.,32.],np.float32)-base)*dense[...,None]
    relief = .012*grain+.009*fine+.012*mottle+.008*folds
    relief += -.062*pore+.038*stubble-crease+.087*vein+.058*healed+.09*roots
    relief += scar_detail+.015*scar*folds
    # Oily T-zone, drier growth in the shaved temples and scalp.
    oil = nose+.52*g(b,56.)*g(z-1794.,26.)*front+.41*rim+.67*lips
    rough = .52+neck*(-.082*oil+.037*whiskers+.044*growth+.031*bald
                      +.042*flush+.035*grain+.027*fine
                      +.11*pore+.101*stubble+.13*roots+.08*brow+.23*crease)
    return _byte(base),np.clip(rough-.076*scar*neck,.31,.79),relief*neck


def _finish(height,span=SPAN):
    """Tangent relief and local occlusion. Work in strips for large masters."""
    h,w = height.shape
    sx,sy = np.array([w,h])/span
    normal = np.empty((h,w,3),np.uint8)
    ao = np.empty((h,w),np.uint8)
    for start in range(0,h,96):
        rows = np.arange(start,min(h,start+96))
        a = height[rows]
        above,below = height[np.minimum(rows+1,h-1)],height[np.maximum(rows-1,0)]
        right,left = np.roll(a,-1,axis=1),np.roll(a,1,axis=1)
        du,dv = (left-right)*(.5*sx),(below-above)*(.5*sy)
        inv = 1./np.sqrt(1.+du*du+dv*dv)
        normal[rows] = _byte(127.5*(1.+np.stack((du*inv,dv*inv,inv),axis=-1)))
        slope = np.zeros_like(a)
        for neighbour,factor in ((above,sy),(below,sy),(right,sx),(left,sx)):
            slope += np.maximum(0.,(neighbour-a)*factor)**2
        ao[rows] = _byte(255./(1.+.25*slope))
    return normal,ao


def _pack_cap(body,sources,dots,full_width):
    """Fill the crown island from the same physical sources as its border."""
    h,w = body["height_mm"].shape
    n = round(full_width*CAP_FRACTION)
    start = full_width-n
    cut = round(GUTTER*full_width)
    strip = (np.arange(start)-cut)%w
    side = slice(start,full_width)
    out = {}
    for name,array in body.items():
        full = np.empty((h,full_width,*array.shape[2:]),array.dtype)
        full[:,:start] = array[:,strip]
        full[:,side] = {"base":COMPLEXION,"normal":[128,128,255],
                        "orm":[255,130,0],"height_mm":0.}[name]
        out[name] = full
    # Leave room for the wider sagittal axis and for mip filtering.
    height = 2*round(.64*n)
    begin = (h-height)//2
    k = np.linspace(1868.,1830.,1025)
    radii = width(k)
    step = CAP_MM/n
    dx = (np.arange(n,dtype=np.float32)+.5-n*.5)*step
    for j in range(0,height,96):
        row = np.arange(begin+j,begin+min(j+96,height))
        dy = (row.astype(np.float32)+.5-h*.5)*step
        x,y = np.broadcast_arrays(dx[None,:],dy[:,None])
        z = np.interp(np.hypot(x,y/CAP_ASPECT),radii,k).astype(np.float32)
        u = R*np.arctan2(x,-y/CAP_ASPECT)
        fields,grains = _planar(x,y,sources,dots)
        grains.append(np.zeros_like(z))
        base,rough,relief = _surface(u,z,fields,grains)
        out["height_mm"][row,side] = relief
        out["base"][row,side] = base
        out["orm"][row,side,1] = _byte(255.*rough)
    block = slice(begin,begin+height)
    normal,ao = _finish(out["height_mm"][block,side],(CAP_MM,height*step))
    out["normal"][block,side] = normal
    out["orm"][block,side,0] = ao
    return out


def maps(size=2048,seed=367):
    """Return RGB8 base, tangent normal and occlusion/roughness/metalness.

    Width is twice the height. height_mm is the unquantized detail master.
    """
    size = int(size)
    if size < 128 or size % 2:
        raise ValueError("Choose an even width of at least 128 pixels")
    w,h = round(size*BODY_FRACTION),size//2
    rng = np.random.default_rng(seed)
    shape = h,w
    sources = [_field(rng,k,b) for k,b in ((11.,.85),(7.,1.11),(2.18,.82),
                                           (.61,.94),(1.21,.47),(.26,1.03))]
    freckles = _spots(shape,rng,.017,.47)
    pores = _spots(shape,rng,2.61,.099)
    stubble = _spots(shape,rng,1.41,.129)
    roots = _brow_roots(shape)
    base = np.empty((h,w,3),np.uint8)
    orm = np.zeros((h,w,3),np.uint8)
    height = np.empty((h,w),np.float32)
    uu = (np.arange(w,dtype=np.float32)[None,:]+.5)/w
    u = (uu-.5)*SPAN[0]
    for start in range(0,h,96):
        rows = slice(start,min(h,start+96))
        vv = (np.arange(rows.start,rows.stop,dtype=np.float32)[:,None]+.5)/h
        vv = np.clip(vv,GUTTER,1.-GUTTER)
        z = _parallel(1604.+(vv-GUTTER)*SPAN[1])
        grains = [v[rows] for v in (pores,stubble,freckles,roots)]
        fields = [_sample(k,uu,vv) for k in sources]
        _crown(u,z,fields,grains,sources,(pores,stubble,freckles))
        base[rows],rough,height[rows] = _surface(u,z,fields,grains)
        orm[rows,:,1] = _byte(255.*rough)
    normal,orm[...,0] = _finish(height)
    return _pack_cap(dict(base=base,normal=normal,orm=orm,height_mm=height),
                     sources,(pores,stubble,freckles),size)


def material_kwargs(size=2048,seed=367,*,surface_detail=False):
    m = maps(size=size,seed=seed)
    extra = dict(normal_map=m["normal"],normal_scale=1.12,
                 occlusion_map=m["orm"],occlusion_strength=.82) if surface_detail else {}
    return dict(base_color="#ffffff",metallic=0.,roughness=1.,
                base_map=m["base"],mr_map=m["orm"],**extra)
