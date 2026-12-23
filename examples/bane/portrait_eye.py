"""Concentric iris and sclera charts for the continuous corneal surface.

The coloured iris lies beneath a smooth tear film. Its radial structure
changes pigment without embossing the outer surface of the cornea.
Highlights must come from the lights and move with the head and camera.
"""
import numpy as np
from scipy.ndimage import gaussian_filter, map_coordinates

from portrait_eyes import IRIS, PUPIL, RX, RZ
from portrait_planes import ramp, g
from portrait_skin import _byte, _splat


def _rays(rng,theta,radius,n,rings):
    """An irregular radial field that is continuous across the azimuth cut."""
    samples = rng.standard_normal((rings,n),dtype=np.float32)
    return 1.89*map_coordinates(samples,(radius*rings,theta*n),order=3,
                                mode="grid-wrap",prefilter=False)


def _iris(x,y,rng):
    radius = IRIS*np.hypot(x,y)/.485
    t = np.arctan2(y,x)/(2.*np.pi)
    f = (radius-PUPIL)/(IRIS-PUPIL)
    # Broad chromatic sectors distorted by the contraction of the iris.
    sector = _rays(rng,t,f,21,2)
    warp = t+.0023*_rays(rng,t,f,37,4)+.00073*_rays(rng,t,f,92,6)
    web = _rays(rng,warp,f,82,4)
    fibres = _rays(rng,warp,f,297,3)
    grain = _rays(rng,warp,f,473,17)
    ridges = _rays(rng,warp,f,68,11)
    # Broken amber collarette enclosing a narrower, warmer pupillary zone.
    band = 3.46+.17*_rays(rng,t,f*0.,54,1)+.086*web
    amber = ramp(radius,band+.49,band-.22)
    border = g(radius-band,.109)*np.clip(.88+.33*web,0.,1.)
    crypt = ramp(ridges+.43*sector,-.87,-2.41)*g(radius-3.95,.8)
    striae = g(np.cos(radius*17.+1.08*web+.14*fibres),.24)*g(radius-5.17,.42)
    colour = np.array([84.,89.,88.],np.float32)
    warm = np.array([19.,-1.,-22.],np.float32)
    base = colour+warm*amber[...,None]
    contrast = 8.*sector+9.*web+11.*fibres+5.3*grain-7.*striae
    base += contrast[...,None]*np.array([.97,1.,.88],np.float32)
    base += border[...,None]*np.array([18.,13.,7.],np.float32)
    base *= 1.-.54*crypt[...,None]
    ring = ramp(radius,5.42+.069*web,6.14+.022*fibres)
    rim = np.array([36.,39.,37.],np.float32)
    base += ring[...,None]*(rim-base)
    edge = ramp(radius,PUPIL+.32+.034*fibres,PUPIL)
    base += edge[...,None]*(np.array([19.,16.,15.],np.float32)-base)
    return np.maximum(base,10.),np.full_like(x,.144)


def _capillaries(n,rng):
    """Short, tapered branches growing in from the conjunctival edge."""
    field = np.zeros((n,n),np.float32)
    count = 107
    phase,start,length,bend,tip,opacity = rng.uniform(size=(6,count,1))
    a = np.linspace(0.,1.,163)
    d = (.247+.11*start)*(1.-a)+(.077+.088*length)*a
    theta = np.pi*2.*phase+.28*(bend-.5)*a
    theta += .025*np.sin(17.*a+tip*79.)+.014*np.sin(33.*a+start*107.)
    def paint(distance,angle,tone):
        x,y = n*distance*np.cos(angle),n*distance*np.sin(angle)
        span = np.hypot(np.gradient(x,axis=1),np.gradient(y,axis=1))
        _splat(field,x+.5*n-.5,y+.5*n-.5,tone*span)
    paint(d,theta,(.37+.56*opacity)*(1.-a**3)*n/520.)
    d0 = d[:,92:93]
    branch = theta[:,92:93]+.43*(tip-.5)*a+.016*np.sin(29.*a)
    paint(d0*(1.-.23*a),branch,(.19+.47*opacity)*(1.-a)*n/540.)
    return np.minimum(1.,gaussian_filter(field,.68*n/512.))


def _sclera(x,y,rng):
    theta = np.arctan2(y,x)
    alpha = 2.*np.pi*np.hypot(x,y)
    radial = 1./np.hypot(np.cos(theta)/RX,np.sin(theta)/RZ)
    gap = radial*np.minimum(alpha,np.pi/2.)-radial*np.arcsin(IRIS/radial)
    side = ramp(gap,.03,7.74)
    veins = _capillaries(len(x),rng)*ramp(gap,.36,4.1)
    limbus = ramp(gap,1.15,-.39)
    vessel = _rays(rng,theta/(2.*np.pi),alpha,79,7)
    tone = _rays(rng,theta/(2.*np.pi),alpha,27,4)
    base = np.array([136.,122.,115.],np.float32)+(1.97*vessel+3.65*tone)[...,None]
    base += np.array([-27.,-47.,-46.],np.float32)*side[...,None]
    base += np.array([-15.,-55.,-45.],np.float32)*veins[...,None]
    base += limbus[...,None]*(np.array([75.,76.,72.],np.float32)-base)
    return base,.165+.147*ramp(gap,0.,5.6)


def maps(material="iris",size=512,seed=367):
    if material not in ("iris","sclera"):
        raise ValueError("Choose iris or sclera")
    if size < 64:
        raise ValueError("Eye maps require at least 64 pixels")
    v = (np.arange(size,dtype=np.float32)+.5)/size-.5
    x,y = np.meshgrid(v,v)
    recipe = _iris if material=="iris" else _sclera
    base,rough = recipe(x,y,np.random.default_rng(seed))
    normal = np.empty_like(base,np.uint8)
    normal[:] = [128,128,255]
    orm = np.zeros_like(normal)
    orm[...,0] = 255
    orm[...,1] = _byte(255.*rough)
    return dict(base=_byte(base),normal=normal,orm=orm,height_mm=np.zeros_like(x))


def material_kwargs(material="iris",size=512,seed=367):
    m = maps(material,size,seed)
    return dict(base_color="#ffffff",metallic=0.,roughness=1.,
                base_map=m["base"],mr_map=m["orm"])
