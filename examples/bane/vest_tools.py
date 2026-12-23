"""Local pattern tools for making garments and hardware. Coordinates in mm."""
from dataclasses import dataclass,field
import numpy as np
from scipy.interpolate import CubicSpline,PchipInterpolator
from frame import DETAIL
from surface import Part

PI=np.pi
def unit(x):
    return x/np.maximum(1.e-13,np.linalg.norm(x,axis=-1,keepdims=True))
def dot(x,y): return np.sum(x*y,axis=-1,keepdims=True)
def ease(t):
    t=np.clip(t,0.,1.)
    return t*t*(3.-2.*t)
def g(x,c,w): return np.exp(-((x-c)/w)**2)
def xyz(*t): return np.stack(np.broadcast_arrays(*t),axis=-1)
def lift(v): return np.asarray(v)[...,None]
def pathlen(p,axis=0):
    a=np.linalg.norm(np.diff(p,axis=axis),axis=-1)
    return np.cumsum(np.insert(a,0,0.,axis=axis),axis=axis)

def grid(rows,cols):
    first=np.arange(rows*cols).reshape(rows,cols)[:-1,:-1].ravel()
    return (first[:,None,None]+np.array([[0,1,cols],[cols,1,cols+1]])).reshape(-1,3)

def normals(v,f,weld=True):
    edges=v[f]
    ns=unit(np.cross(edges[:,1]-edges[:,0],edges[:,2]-edges[:,0]))
    if weld:
        common,idx=np.unique(np.round(v,5),axis=0,return_inverse=True)
        idx=idx.ravel()
    else: common,idx=v,np.arange(len(v))
    n=np.zeros_like(common)
    for i in range(3):
        a=unit(edges[:,(i+1)%3]-edges[:,i])
        b=unit(edges[:,(i+2)%3]-edges[:,i])
        np.add.at(n,idx[f[:,i]],ns*np.arccos(np.clip(dot(a,b),-1.,1.)))
    return unit(n[idx])

def shape(detail,study,game,master,mid,far):
    return (study,game,master,mid,far)[DETAIL.index(detail)]

@dataclass
class Cloth:
    # UVs here are pattern coordinates in 100 mm repeats. Atlas selection
    # and seam padding belong to the material pass. Retain millimetre scale.
    detail:str
    key:str
    group:str
    mat:str
    v:list=field(default_factory=list)
    f:list=field(default_factory=list)
    uv:list=field(default_factory=list)
    shade:list=field(default_factory=list)
    count:int=0
    def step(self,*vals): return shape(self.detail,*vals)
    def append(self,v,f,uv,shade=1.,reverse=False):
        v=np.asarray(v).reshape(-1,3)
        f=np.array(f,dtype=np.int32).reshape(-1,3)
        self.v.append(v)
        self.f.append((f[:,::-1] if reverse else f)+self.count)
        self.uv.append(np.asarray(uv).reshape(-1,2))
        self.shade.append(np.broadcast_to(np.asarray(shade).reshape(-1,1),(len(v),3)))
        self.count+=len(v)
    def grid(self,p,uv=None,shade=1.,reverse=False):
        m,n=p.shape[:2]
        if uv is None:
            u=pathlen(p,1)
            v=pathlen(p)
            uv=xyz(u,v)
        self.append(p,grid(m,n),uv,shade,reverse)
    def part(self,weld=True):
        v=np.vstack(self.v)
        f=np.vstack(self.f)
        uv=np.vstack(self.uv)/100.
        n=normals(v,f,weld)
        c=np.clip(np.vstack(self.shade),0.,1.)
        if not np.isfinite(v).all() or np.linalg.norm(n,axis=-1).min()<.99:
            raise ValueError(f"Bad drape on {self.key}")
        part=Part(self.key,self.group,self.mat,v,f,uv,n,None if np.min(c)==1 else c)
        part.cap_fans=getattr(self,'fans',[])
        return part

def cut_frame(p,guide):
    tangent=unit(np.gradient(p,axis=0))
    if np.ndim(guide)==1:
        guide=np.broadcast_to(guide,p.shape)
    vertical=unit(guide-dot(guide,tangent)*tangent)
    return tangent,unit(np.cross(vertical,tangent)),vertical

def ellipse(n,angle=0.):
    t=np.linspace(angle,angle+2*PI,n+1)
    return xyz(np.cos(t),np.sin(t))

def profile(w,d,r,n):
    # rounded rectangle with true flat portions, counterclockwise in section
    x=w*.5
    y=d*.5
    r=np.clip(r,.01,min(x,y)*.985)
    t=np.linspace(0,.5*PI,n+1)
    coords=[]
    for i,(dx,dy) in enumerate(((1,1),(-1,1),(-1,-1),(1,-1))):
        a=t+i*.5*PI
        coords.extend(xyz(dx*(x-r)+r*np.cos(a),dy*(y-r)+r*np.sin(a)))
    return np.vstack((coords,coords[0]))

def sweep(b,p,section,guide,*,loop=False,caps=True,shade=1.,roll=0.):
    """Transport a section in the guide plane. Seam along the underside."""
    p=np.asarray(p)
    if loop:
        tangent=unit(unit(np.roll(p,-1,axis=0)-p)+unit(p-np.roll(p,1,axis=0)))
        up=unit(guide-dot(guide,tangent)*tangent)
        side=unit(np.cross(up,tangent))
    else:
        _,side,up=cut_frame(p,guide)
    if np.any(roll):
        co,si=lift(np.cos(roll)),lift(np.sin(roll))
        side,up=co*side+si*up,co*up-si*side
    cross=np.asarray(section)
    if cross.ndim==2: cross=np.broadcast_to(cross,(len(p),*cross.shape))
    a=p[:,None,:]+side[:,None,:]*cross[:,:,:1]+up[:,None,:]*cross[:,:,1:]
    if loop:
        a=np.concatenate([a,a[:1]])
        if np.ndim(shade)>0: shade=np.concatenate([shade,shade[:1]])
    uv=xyz(np.broadcast_to(pathlen(a,1).mean(axis=0),a.shape[:2]),pathlen(a.mean(axis=1))[:,None])
    b.grid(a,uv,shade)
    if not loop and caps:
        for k in (0,-1):
            # The two long cloth edges should meet across the thickness.
            # A fan to a single point folds through a curved, narrow tape
            # once it has been drawn across the raised chest.
            r=a[k,:-1]
            m=len(r)
            if b.key in ('harness_bridges','harness_spine','harness_tails'):
                h=m//4
                assert h*4==m and h>=2
                tr,tl,bl,br=h-1,h,3*h-1,3*h
                f=[(tr,tl,br),(br,tl,bl)]
                for _ in range(h-1):
                    f.extend(((tl,tl+1,bl),(bl,tl+1,bl-1),
                              (tr,br,tr-1),(tr-1,br,br+1)))
                    tr-=1; tl+=1; bl-=1; br+=1
                b.append(r,f,cross[k,:-1],.8,k==0)
                continue
            f=xyz(np.arange(m),np.roll(np.arange(m),-1),np.full(m,m))
            if not hasattr(b,'fans'): b.fans=[]
            b.fans.append((b.count,b.count+m))
            b.append(np.vstack((r,r.mean(axis=0))),f,np.vstack((cross[k,:-1],cross[k,:-1].mean(axis=0))),.8,k==0)
    return a

def curve(p,count,*,closed=False,smooth=True):
    points=np.array(p,dtype=float)
    if closed:
        points=np.vstack((points,points[0]))
    d=pathlen(points)
    if smooth: path=CubicSpline(d,points,bc_type='periodic' if closed else 'not-a-knot')
    else: path=PchipInterpolator(d,points)
    return path(np.linspace(0,d[-1],count,endpoint=not closed))
