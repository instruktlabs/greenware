"""Small fabrication helpers for the head harness.

All dimensions here are millimetres on the shared character frame. Plates
are mapped from measured flat outlines, including real cut-outs, into the
local compound surface. They have a return, a back face and two rounded
shoulders. Swept sections retain an independent arc-length coordinate.
"""
import numpy as np
from dataclasses import dataclass
from scipy.interpolate import CubicSpline, PchipInterpolator
from scipy.spatial import Delaunay
import shapely
from surface import Part
from frame import DETAIL
from portrait_topology import bands, normals, unit


def size(detail,*values):
    return values[DETAIL.index(detail)]


@dataclass
class Fitting(Part):
    """Keep an independent unwrapped chart and physical tiled coordinates."""
    chart_mm: np.ndarray | None = None
    wear: np.ndarray | None = None


def part(key,mat,v,f,uv,n=None,colors=None,*,chart_mm,wear):
    if n is None:
        n = normals(v,f)
    return Fitting("mask_"+key,"mask",mat,v,f,uv,n,colors,bind="head",
                   chart_mm=chart_mm,wear=wear)


def together(key,mat,items):
    """Pack repeated small fittings in one part, preserving each UV island."""
    n = int(np.ceil(np.sqrt(len(items))))
    verts,faces,norm,uv,color,chart,wear = [],[],[],[],[],[],[]
    start = 0
    for j,p in enumerate(items):
        verts.append(p.vertices)
        faces.append(start+p.faces)
        norm.append(p.normals)
        uv.append((p.uv*.96+[j%n+.02,j//n+.02])/n)
        color.append(p.colors if p.colors is not None else np.ones_like(p.vertices))
        chart.append(p.chart_mm+[47.*j,23.*j])
        wear.append(p.wear)
        start += len(p.vertices)
    return part(key,mat,*[np.vstack(a) for a in (verts,faces,uv,norm,color)],
                chart_mm=np.vstack(chart),wear=np.concatenate(wear))


def outline(points,radius,step,segments,hole=False):
    """Sample smooth corners and preserve every change in contour."""
    p = np.asarray(points,float)
    area = np.sum(p[:,0]*np.roll(p[:,1],-1)-p[:,1]*np.roll(p[:,0],-1))
    if (area<0.) != hole:
        p = p[::-1]
    d = np.roll(p,-1,axis=0)-p
    length = np.linalg.norm(d,axis=1)
    axis = unit(d)
    cuts = np.minimum(.39*np.minimum(length,np.roll(length,1)),radius)
    if radius==0.:
        # Holes on a perforated plate are already sampled in angle.
        return p
    a = p-cuts[:,None]*np.roll(axis,1,axis=0)
    b = p+cuts[:,None]*axis
    corners = []
    t = np.linspace(0.,1.,segments+1)[:-1,None]
    for i,next_a in enumerate(np.roll(a,-1,axis=0)):
        corners.append((1.-t)**2*a[i]+2.*(1.-t)*t*p[i]+t*t*b[i])
        n = max(1,int(np.ceil(np.linalg.norm(next_a-b[i])/step)))
        corners.append(np.linspace(b[i],next_a,n+1)[:-1])
    return np.vstack(corners)


def _edges(poly):
    tangents = unit(np.roll(poly,-1,axis=0)-poly)
    tangents = unit(np.roll(tangents,1,axis=0)+tangents)
    return np.column_stack((tangents[:,1],-tangents[:,0]))


def _triangles(loops,step,key):
    verts = np.concatenate(loops)
    p = shapely.Polygon(loops[0],holes=loops[1:])
    if not p.is_valid:
        raise ValueError(f"{key} outline crosses")
    # The interiors of densely perforated sheets are entirely supported
    # by their rims. Solid pieces receive staggered samples for curvature.
    if step is not None:
        u,z = verts.min(axis=0)
        U,Z = verts.max(axis=0)
        x,y = np.meshgrid(np.arange(u,U+.01,step),np.arange(z,Z+.01,.866*step))
        x[::2] += .5*step
        keep = shapely.contains_xy(p.buffer(-.58*step),x,y)
        verts = np.vstack((verts,np.column_stack((x[keep],y[keep]))))
    tri = Delaunay(verts-verts.mean(axis=0)).simplices
    a,b,c = verts[tri].transpose(1,0,2)
    area = (b[:,0]-a[:,0])*(c[:,1]-a[:,1])-(b[:,1]-a[:,1])*(c[:,0]-a[:,0])
    tri = tri[area>1.e-9]
    tri = tri[shapely.contains_xy(p,*verts[tri].mean(axis=1).T)]
    # Every edge of each opening must be present exactly once.
    if len(tri) != 2*len(verts)-sum(map(len,loops))-2+2*(len(loops)-1):
        edges = np.vstack((tri[:,[0,1]],tri[:,[1,2]],tri[:,[2,0]]))
        ee,num = np.unique(np.sort(edges,axis=1),axis=0,return_counts=True)
        ring = ee[num==1]
        raise ValueError(f"{key} lost part of its rim {len(tri)} vs {2*len(verts)-sum(map(len,loops))-2+2*(len(loops)-1)}. {ring[np.diff(ring,axis=1).ravel()!=1][:10]}")
    return verts,tri


def plate(key,mat,detail,project,shape,*,thick=3.,bevel=.85,corner=3.,
          windows=(),step=4.,h=0.,flip=False,grille=False):
    """Project the design surface with positive height towards the camera side."""
    step *= size(detail,1.,1.6,.54,2.6,4.3)
    ns = size(detail,4,3,7,2,1)
    if grille:
        ns = min(ns,2)
    loops = [outline(shape,corner,step,ns)]
    loops.extend(outline(w,0. if grille else corner,step,ns,True) for w in windows)
    uv,tri = _triangles(loops,None if grille else step,key)
    n = len(uv)
    lo,hi = uv.min(axis=0),uv.max(axis=0)
    scaled = .005+.48*(uv-lo)/(hi-lo)
    xyz = [project(*uv.T,h),project(*uv.T,h-thick)]
    vertices_uv = [scaled*[1.,1.53],np.column_stack((1.-scaled[:,0],scaled[:,1]*1.53))]
    metric = [uv,uv*[-1.,1.]]
    edge = np.zeros(n)
    edge[:sum(map(len,loops))] = .66
    wear = [edge,edge*.18]
    if flip:
        for coords in vertices_uv:
            coords[:,0] = 1.-coords[:,0]
        metric = [k*[-1.,1.] for k in metric]
    faces = [tri,n+tri[:,::-1]]
    # The ring vertices on each side share normals before their UV split.
    start = 0
    next_id = 2*n
    wall_rows = []
    sections = size(detail,3,2,5,1,1) if not grille else 1
    if bevel>0.00001:
        angle = np.linspace(0.,np.pi/2.,sections+1)[1:]
        profile = [(np.sin(a)*bevel,h-(1.-np.cos(a))*bevel) for a in angle]
        profile += [(np.sin(a)*bevel,h-thick+(1.-np.cos(a))*bevel) for a in angle[::-1]]
    else:
        profile = []
    for loop in loops:
        offset = _edges(loop)
        m = len(loop)
        ids = start+np.arange(m)
        rows = [ids]
        for bulge,height in profile:
            ring = loop+offset*bulge
            xyz.append(project(*ring.T,height))
            rows.append(np.arange(next_id,next_id+m))
            next_id += m
        rows.append(n+ids)
        rows = np.array(rows)
        wall_rows.append(rows)
        faces.append(bands(rows,flip=True))
        start += m
    xyz = np.vstack(xyz)
    f = np.vstack(faces)
    if flip:
        f = f[:,::-1]
    nn = normals(xyz,f)
    # Separate planar front/back islands and unfolded wall strips.
    vout,nout,fout = [xyz[:2*n]],[nn[:2*n]],[f[:len(tri)*2]]
    base = 2*n
    for j,rows in enumerate(wall_rows):
        ix = np.column_stack((rows,rows[:,0]))
        uv2 = np.stack(np.meshgrid(np.linspace(.005,.995,ix.shape[1]),
                                  np.linspace(.005,.995,ix.shape[0])),axis=-1)
        uv2[...,1] = .76+.235*(j+uv2[...,1])/len(wall_rows)
        if not flip:
            uv2[...,0] = 1.-uv2[...,0]
        # Unroll each return by its own actual length. A line of wear
        # fades under the plate and is strongest at the rolled shoulder.
        arc = np.r_[0.,np.cumsum(np.linalg.norm(np.diff(xyz[ix[0]],axis=0),axis=1))]
        ds = np.linalg.norm(np.diff(xyz[ix],axis=0),axis=-1).mean(axis=1)
        extent = np.r_[0.,np.cumsum(ds)]
        metric.append(np.stack(np.meshgrid(arc if flip else -arc,extent+17.*j),axis=-1).reshape(-1,2))
        fraction = extent/extent[-1]
        k = np.interp(fraction,[0.,.18,.39,.69,.89,1.],[.66,1.,.7,.27,.15,.1188])
        wear.append(np.repeat(k,ix.shape[1]))
        vertices_uv.append(uv2.reshape(-1,2))
        vout.append(xyz[ix.ravel()])
        nout.append(nn[ix.ravel()])
        fout.append(bands(np.arange(ix.size).reshape(ix.shape)+base,flip=not flip,wrap=False))
        base += ix.size
    return part(key,mat,np.vstack(vout),np.vstack(fout),np.vstack(vertices_uv),np.vstack(nout),
                chart_mm=np.vstack(metric),wear=np.concatenate(wear))


def path_spline(path):
    v = np.asarray(path,float)
    ds = np.linalg.norm(np.diff(v,axis=0),axis=1)
    t = np.r_[0.,ds.cumsum()]
    curve = CubicSpline(t/t[-1],v,bc_type="natural")
    return curve,t[-1]


def radial_profile(curve, r):
    """Interpolate each measured radius at its physical station on the rail."""
    path = np.linspace(0.,1.,len(curve.x))
    samples = np.interp(np.linspace(0.,1.,len(r)),path,curve.x)
    return PchipInterpolator(samples,r)


def turn(key,mat,path,radii,n,*,cut=None,shade=None):
    """Lathed section swept on a transported frame, with flat closed ends.

    Optional material cuts are applied after the shared normal calculation.
    """
    v = np.asarray(path,float)
    m = len(v)
    distance = np.r_[0.,np.cumsum(np.linalg.norm(np.diff(v,axis=0),axis=1))]
    if not np.all(np.diff(distance)>0.):
        raise ValueError("Coincident stations on "+key)
    tangent = unit(np.gradient(v,distance,axis=0))
    anchor = np.eye(3)[np.argmin(np.abs(tangent[0]))]
    across = np.zeros_like(v)
    across[0] = unit(np.cross(tangent[0],anchor))
    for i in range(1,m):
        a = across[i-1]
        across[i] = a-tangent[i]*np.dot(tangent[i],a)
        across[i] /= max(np.linalg.norm(across[i]),1e-10)
    side = np.cross(tangent,across)
    a = np.arange(n)[None,:,None]*2*np.pi/n
    p = v[:,None,:]+np.broadcast_to(np.asarray(radii,float),(m,))[:,None,None]*(
        np.cos(a)*across[:,None,:]+np.sin(a)*side[:,None,:])
    idx = np.arange(m*n).reshape(m,n)
    tris = bands(idx)
    nn = normals(p.reshape(-1,3),tris).reshape(m,n,3)
    colors = np.ones_like(p)
    if shade is not None:
        colors *= np.asarray(shade)[:,None,None]
    sections = [(0,m-1,key,mat)] if cut is None else cut
    # Follow the true distance over each bead, even when the z extent of
    # a collar is tiny. Brush marks across U run around the turned piece.
    arc = np.r_[0.,np.cumsum(np.linalg.norm(np.diff(p,axis=0),axis=-1).mean(axis=1))]
    diameter = np.broadcast_to(np.asarray(radii,float),(m,))
    circumference = np.mean(diameter)*2.*np.pi
    span = np.ptp(diameter)
    crest = (diameter-diameter.min())/max(.36,span)
    exposure = .17+.73*crest
    exposure[[0,-1]] = .69
    parts = []
    for start,end,label,finish in sections:
        rows = end-start+1
        sl = slice(start,end+1)
        col = np.r_[np.arange(n),0]
        xyz = p[sl][:,col].reshape(-1,3)
        norm = nn[sl][:,col].reshape(-1,3)
        color = colors[sl][:,col].reshape(-1,3)
        uv = np.stack(np.meshgrid(np.linspace(.004,.996,n+1),np.linspace(.004,.735,rows)),axis=-1)
        uv = uv.reshape(-1,2)
        metric = np.stack(np.meshgrid(np.linspace(0.,circumference,n+1),arc[sl]),axis=-1).reshape(-1,2)
        wear = np.repeat(exposure[sl],n+1)
        f = bands(np.arange(len(xyz)).reshape(rows,n+1),wrap=False)
        for i,flip in ((0,True),(-1,False)):
            if (flip and start!=0) or (not flip and end!=m-1):
                continue
            ring = np.arange(n)+len(xyz)
            cap = np.stack((ring,np.roll(ring,-1),np.full(n,len(xyz)+n)),axis=1)
            f = np.vstack((f,cap[:,::-1] if flip else cap))
            xyz = np.vstack((xyz,p[i],v[i]))
            norm = np.vstack((norm,np.tile(tangent[i]*(-1 if flip else 1),(n+1,1))))
            color = np.vstack((color,colors[i],colors[i,0]))
            st = a.ravel()
            cap_uv = np.column_stack((np.cos(st),np.sin(st)*(-1 if flip else 1)))
            uv = np.vstack((uv,np.vstack((cap_uv,[0.,0.]))*.114+[.25 if flip else .75,.866]))
            metric = np.vstack((metric,np.vstack((cap_uv,[0.,0.]))*diameter[i]+[67.,arc[i]]))
            wear = np.r_[wear,np.full(n,.69),.23]
        parts.append(part(label,finish,xyz,f,uv,norm,color,chart_mm=metric,wear=wear))
    return parts[0] if cut is None else parts


def tube(key,mat,path,r,detail,*,rings=20,sides=14):
    n = max(6,round(sides*size(detail,1.,.7,1.7,.50,.35)))
    m = max(len(path),round(rings*size(detail,1.,.68,1.65,.42,.24)))
    curve,length = path_spline(path)
    t = np.linspace(0.,1.,m)
    if not np.isscalar(r):
        r = radial_profile(curve,r)(t)
    return turn(key,mat,curve(t),r,n)


def rivet(key,mat,origin,axis,r,detail,profile=None):
    """Button, countersunk cap or clamp stud on a specified axis."""
    if profile is None:
        profile = [(-.18,.82),(.08,1.),(.29,.94),(.46,.68),(.51,.38)]
    a = np.asarray(profile,float)
    if detail=="far" and len(a)>3:
        a = a[[0,len(a)//2,-1]]
    v = np.asarray(origin)+a[:,:1]*r*unit(np.array(axis,float))
    return turn(key,mat,v,a[:,1]*r,size(detail,14,10,22,8,6))
