"""Physical 128 mm repeat for machined, coated and flexible surfaces.

The mask's modelling program keeps both its unique local UV islands and a
second chart measured along the actual metal. prepare() selects the latter
at the material boundary. The polished shoulders follow the rolled edges
and the apices of the machined beads. Fine abrasion wraps in both axes.
"""
from dataclasses import replace
from zlib import crc32

import numpy as np
from scipy.ndimage import gaussian_filter, map_coordinates


TILE_MM = 128.

# sRGB, linear roughness and metallic response, specular variation,
# height gain, directional grain and diffuse colour at a fresh cut.
RECIPES = {
    "metal":      ((151,143,131),.462,.864,.082,.79,1.,(190,188,180)),
    "steel":      ((112,110,105),.513,.795,.081,.86,.71,(171,168,157)),
    "blacksteel": ((69,66,63),.551,.718,.076,.82,.58,(132,126,114)),
    "enamel":     ((67,79,83),.559,.228,.061,1.04,.21,(144,134,117)),
    "crown":      ((49,59,65),.604,.151,.066,.86,.32,(88,86,76)),
    "rubber":     ((38,36,33),.698,0.,.056,1.33,.06,(61,59,56)),
}


def _byte(v):
    return np.clip(np.rint(v),0.,255.).astype(np.uint8)


def _ease(x):
    a = np.clip(x,0.,1.)
    return (3.-2.*a)*a*a


def _field(rng,size,x,y):
    """Periodic value field with different physical grain lengths on each axis."""
    w,h = max(4,round(TILE_MM/x)),max(4,round(TILE_MM/y))
    grid = rng.standard_normal((h,w),dtype=np.float32)
    a = (np.arange(size,dtype=np.float32)+.5)/size
    v,u = np.broadcast_arrays(a[:,None]*h,a[None,:]*w)
    return 1.92*map_coordinates(grid,(v,u),order=3,mode="grid-wrap",prefilter=False)


def _marks(rng,n,brush):
    """Individual broken scores. Length, angle, taper and radius vary per mark."""
    total = 492
    phase,shift,gain,extent,slant,bow,k = rng.random((7,total,1))
    a = np.linspace(-.5,.5,139)[None,:]
    angle = np.where(slant<.68*brush,.41*(k-.5),np.pi*k)
    length = .65+19.*extent**3.55
    step = a*length
    curl = .096*(bow-.5)*np.sin(8.*a+12.*shift)
    x = n*(phase+(step*np.cos(angle)+curl*np.sin(angle))/TILE_MM)-.5
    y = n*(shift+(step*np.sin(angle)-curl*np.cos(angle))/TILE_MM)-.5
    u,v = np.floor(x).astype(int),np.floor(y).astype(int)
    dx,dy = x-u,y-v
    weight = .153*length*(n/TILE_MM)**2/len(a[0])
    weight = weight*(1.-3.95*a*a)*(.27+1.31*gain**2)*(.69+.31*np.sin(26.*a+52.*bow))
    field = np.zeros((n,n),np.float32)
    for i,uweight in ((0,1.-dx),(1,dx)):
        for j,vweight in ((0,1.-dy),(1,dy)):
            np.add.at(field,((v+j)%n,(u+i)%n),weight*uweight*vweight)
    return np.minimum(1.,gaussian_filter(field,.056*n/TILE_MM,mode="wrap"))


def _relief(h,spacing):
    left,right = np.roll(h,1,1),np.roll(h,-1,1)
    down,up = np.roll(h,1,0),np.roll(h,-1,0)
    du,dv = (left-right)/(2.*spacing),(down-up)/(2.*spacing)
    inv = 1./np.sqrt(1.+du*du+dv*dv)
    normal = _byte(127.5*(1.+np.stack((du*inv,dv*inv,inv),axis=-1)))
    angle = np.zeros_like(h)
    for neighbour in (left,right,up,down):
        angle += np.maximum(0.,(neighbour-h)/spacing)**2
    return normal,1./(1.+.25*angle)


def maps(material="metal",size=1024,seed=461):
    """Four derived images plus physical scale. No rendering or external I/O."""
    if material not in RECIPES:
        raise ValueError(f"Unknown hardware material {material}")
    if size<64:
        raise ValueError("Use a material width of 64 or more")
    src,rough,metal,spread,gain,brush,cut = RECIPES[material]
    rng = np.random.default_rng(int(seed)+crc32(material.encode()))
    def field(x,y):
        return _field(rng,size,x,y)
    broad = field(9.4,11.2)
    patina = .58*field(3.1,3.6)+.42*field(1.6,1.3)
    speck = field(.41,.47)
    fine = field(.122,.141)
    grind = .86*field(5.1,.19)+.54*field(1.2,.091)
    ground = brush*grind+(1.-brush)*(.55*speck+.47*fine)
    scored = _marks(rng,size,brush)
    # Sparse loss of the finish near buffed regions. Oxidation changes
    # both hue and specular response in the exposed and recessed patches.
    polished = _ease(.39+.48*patina+.19*broad+.11*ground)
    flake = _ease(.55*speck+.42*fine+.28*patina-1.04)
    oxide = _ease(.52*broad+.47*patina+.23*speck-.54)
    scratch = np.clip((.48+.74*polished)*scored+.71*flake,0.,1.)
    scored *= .73+.23*brush+.17*polished
    # Embedded grime collects along broken cuts. Narrow fresh scores
    # through this film still expose the more reflective substrate.
    tarnish = _ease(.85*oxide+.64*patina+.16*ground-.67)
    tarnish *= _ease(1.-scratch)*(.94 if metal>.6 else .47)
    depth = gain*(.0082*ground+.0061*fine+.0041*speck+.012*patina
                  -.075*scored-.046*flake-.012*oxide)
    tint = 3.65*broad+4.4*patina+2.6*speck+1.85*fine+4.8*ground
    if material=="rubber":
        # Vulcanized diamond tread. Pitch lands on an integer tile count.
        a = (np.arange(size,dtype=np.float32)+.5)/size
        x,y = a[None,:],a[:,None]
        one = np.cos(2.*np.pi*(89.*x+112.*y)+.17*patina)
        two = np.cos(2.*np.pi*(89.*x-112.*y)+.13*patina)
        tooth = np.minimum(one,two)
        depth += .047*tooth
        tint = .48*tint+4.4*tooth
    if material=="crown":
        stipple = _ease(.53+.36*speck+.18*fine)
        depth += .018*(stipple-.5)
        tint = .61*tint+3.2*(stipple-.5)
    if material=="enamel":
        # Powder-coat orange peel, subdued away from the frequent rubs.
        depth += .009*speck
        tint *= .79
    depth = gaussian_filter(depth,.037*size/TILE_MM,mode="wrap")
    depth -= depth.mean()
    normal,ao = _relief(depth,TILE_MM/size)
    base = np.array(src,np.float32)+tint[...,None]*np.array([1.,.97,.87],np.float32)
    base += (np.array(cut,np.float32)-base)*scratch[...,None]
    oxide_tone = [3.,-4.,-11.] if metal>.15 else [2.,1.,-.8]
    base += np.array(oxide_tone,np.float32)*oxide[...,None]
    base += tarnish[...,None]*(np.array([54.,43.,31.],np.float32)-base)*.42
    micro = .46*ground+.31*speck+.48*patina+.37*broad+.26*fine-.91*(polished-.5)
    roughness = np.clip(rough+spread*micro+.095*oxide+.076*tarnish-.14*scratch,.298,.855)
    metallic = np.full_like(depth,metal)
    if metal>.2:
        metallic += .031*patina-.13*oxide-.15*tarnish+(.92-metal)*scratch
    packed = _byte(255.*np.stack((ao,roughness,np.clip(metallic,0.,1.)),axis=-1))
    return dict(base=_byte(base),normal=normal,orm=packed,height_mm=depth,tile_mm=TILE_MM)


def material_kwargs(material="metal",size=1024,seed=461,*,surface_detail=False):
    m = maps(material,size,seed)
    extra = dict(normal_map=m["normal"],normal_scale=.9,
                 occlusion_map=m["orm"],occlusion_strength=.92) if surface_detail else {}
    return dict(base_color="#ffffff",metallic=1.,roughness=1.,
                base_map=m["base"],mr_map=m["orm"],**extra)


def prepare(parts):
    """Use the exposed shoulders and actual physical chart of each fitting."""
    result = []
    for p in parts:
        if p.group!="mask" or p.material not in RECIPES:
            result.append(p)
            continue
        if getattr(p,"chart_mm",None) is None or getattr(p,"wear",None) is None:
            raise ValueError(f"Missing mask chart for {p.key}")
        rng = np.random.default_rng(crc32(p.key.encode()))
        uv = p.chart_mm/TILE_MM+rng.uniform(.02,.98,(1,2))
        x,y,z = p.vertices.T
        # The shoulders of each fitting and both edges of a cheek window
        # catch the wear. Protect recessed faces from the stronger polish.
        grain = np.sin(.28*x+.19*z+.37*y)+.65*np.sin(.81*y+.49*x+.23*z)
        rub = .41+.59*_ease(.39+.32*grain)
        exposed = np.minimum(1.,p.wear*rub)
        layer = {
            "metal":(.62,.66,.67),"steel":(.47,.49,.52),
            "blacksteel":(.51,.50,.49),"crown":(.57,.62,.69),
            "rubber":(.68,.69,.72),"enamel":(.54,.55,.59)
        }[p.material]
        core = np.array(layer)
        color = core+(1.-core)*exposed[:,None]
        if p.material in ("steel","metal","blacksteel"):
            # The outside of the cheeks and the centre bends rub first.
            # Trace the exposed crests with a broken, cooler polish.
            location = _ease((-y-174.)/31.)+.68*_ease((np.abs(x)-54.)/22.)
            scuff = _ease(.31+.44*grain+.23*np.sin(1.44*z+2.13*y))
            buff = np.clip(location*scuff*p.wear,0.,1.)
            color += (1.-color)*buff[:,None]*np.array([.61,.73,.85])
            # Soiling against sockets and in the furrows of each bead.
            soot = _ease(1.12-1.53*p.wear)*(.68+.32*scuff)
            color *= 1.-soot[:,None]*[.085,.118,.158]
        if p.key.endswith("_crown_rail"):
            color *= [.82,.88,.97]
        if p.key.endswith("_sockets"):
            color *= [.91,.89,.85]
        if p.colors is not None:
            color *= p.colors
        result.append(replace(p,uv=uv,colors=np.clip(color,0.,1.)))
    return result
