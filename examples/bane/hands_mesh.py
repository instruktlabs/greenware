"""Local quad-cage operations for the hand study. All dimensions are mm.

Each face carries a flattening region and material index. Joint weights use
the same subdivision rule as position. Shared edges get one new point, even
across a texture boundary. Split those points only when writing UVs.
"""
from __future__ import annotations
import numpy as np

def unit(v):
    return v / np.maximum(np.linalg.norm(v, axis=-1, keepdims=True), 1.e-15)


class Cage:
    def __init__(self, bones):
        self.bones = bones
        self.verts = []
        self.quads = []
        self.tags = []

    def put(self, xyz, weights):
        v = [*xyz, *(weights.get(b, 0.) for b in self.bones)]
        self.verts.append(v)
        return len(self.verts)-1

    def quad(self, a,b,c,d, region, nail=0):
        self.quads.append((a,b,c,d))
        self.tags.append((region, nail))

    def strip(self, ring, dst, region, skip=(), nail=0):
        n = len(ring)
        for i in range(n):
            if i not in skip:
                j = (i+1)%n
                # Carry the forearm's single underside seam along the palm.
                label=12 if region==0 and i<n//4 else region+(i>=n//2)
                self.quad(ring[i],ring[j],dst[j],dst[i],label,nail)

    def subdivide(self, times, wrist):
        # Drop unused control points in the thumb socket.
        f = np.array(self.quads)
        tags = np.array(self.tags)
        keep, f = np.unique(f, return_inverse=True)
        wrist = np.searchsorted(keep, wrist)
        p = np.array(self.verts)[keep]
        for _ in range(times):
            p, f, wrist = _refine(p,f,wrist)
            tags = np.repeat(tags,4,axis=0)
        return p, f, tags, wrist


def _refine(p, f, wrist):
    """One Catmull-Clark step, including the open wrist edge."""
    n = len(p)
    face = p[f].mean(axis=1)
    other = np.roll(f,-1,axis=1)
    key = np.minimum(f,other)*n + np.maximum(f,other)
    edges, ids, cnt = np.unique(key, return_inverse=True, return_counts=True)
    a,b = np.divmod(edges,n)
    if cnt.max()>2:
        raise ValueError("a cage edge has three or more faces")
    mid = .5*(p[a]+p[b])
    new = np.zeros_like(mid)
    for i in range(4):
        np.add.at(new,ids[:,i],face)
    new = (new+2*mid)*.25
    new[cnt==1] = mid[cnt==1]
    # (F+2R+(n-3)P)/n. Interior points have equal face and edge valence.
    k = np.maximum(np.bincount(f.ravel(),minlength=n),1)[:,None]
    total = np.zeros_like(p)
    for i in range(4):
        np.add.at(total,f[:,i],face)
    np.add.at(total,a,2*mid)
    np.add.at(total,b,2*mid)
    made = p+(total/k-3*p)/k
    made[wrist] = (.75*p[wrist]+.125*(np.roll(p[wrist],1,0)+np.roll(p[wrist],-1,0)))
    nxt = np.roll(wrist,-1)
    between = np.searchsorted(edges,np.minimum(wrist,nxt)*n+np.maximum(wrist,nxt))
    rim = np.stack((wrist,n+between),axis=1).ravel()
    centre = np.broadcast_to((np.arange(len(f))+n+len(mid))[:,None],f.shape)
    f = np.stack((f,n+ids,centre,n+np.roll(ids,1,1)),axis=2).reshape((-1,4))
    return np.vstack((made,new,face)), f, rim


def stitch(rim, outer):
    """Join two sampled wrist rings in angular order, even at unlike densities."""
    a,b = len(rim),len(outer)
    i=j=0
    faces,tags=[],[]
    while i<a or j<b:
        if (i+.5)*b <= (j+.5)*a:
            faces.append((rim[i%a],rim[(i+1)%a],outer[j%b]))
            tags.append((12 if i<a//4 else int(i>=a//2),0))
            i+=1
        else:
            faces.append((rim[i%a],outer[(j+1)%b],outer[j%b]))
            tags.append((12 if j<b//4 else int(j>=b//2),0))
            j+=1
    return np.array(faces),np.array(tags)


def triangles(p, f):
    """Prefer the shorter of the two diagonals in an unsplit control face."""
    a,b,c,d = p[f,:3].transpose(1,0,2)
    use_bd = ((a-c)**2).sum(axis=1)>((b-d)**2).sum(axis=1)
    q = f.copy()
    q[use_bd] = np.roll(f[use_bd],-1,1)
    return q[:,[0,1,2,0,2,3]].reshape(-1,3)


def normals(xyz,tri):
    a,b,c = xyz[tri].transpose((1,0,2))
    ab,ac,bc=unit(b-a),unit(c-a),unit(c-b)
    total = np.zeros_like(xyz)
    for i,(v,w) in enumerate(((ab,ac),(bc,-ab),(-ac,-bc))):
        cross = np.cross(v,w)
        angle = np.arctan2(np.linalg.norm(cross,axis=1),(v*w).sum(axis=1))
        np.add.at(total,tri[:,i],unit(cross)*angle[:,None])
    return unit(total)


def _relax(p,tri,uv,pins,iterations):
    """Equalize physical texel density without moving the pinned seam."""
    import igl
    data=igl.ARAPData()
    data.energy=igl.ARAP_ENERGY_TYPE_ELEMENTS
    data.max_iter=iterations
    igl.arap_precomputation(np.ascontiguousarray(p,dtype=float),
                           np.ascontiguousarray(tri,dtype=np.int64),2,
                           np.asarray(pins,dtype=np.int32),data)
    return igl.arap_solve(uv[pins],data,uv)


def chart(p,tri,region,physical=False,relax=False):
    """One two-pin conformal map per side of the palm and of each digit."""
    import igl
    a = np.linalg.norm(p-p.mean(axis=0),axis=1).argmax()
    b = np.linalg.norm(p-p[a],axis=1).argmax()
    uv,_ = igl.lscm(np.ascontiguousarray(p, dtype=float),
                    np.ascontiguousarray(tri,dtype=np.int64),
                    np.array([a,b],np.int64),np.array([[0.,0.],[1.,0.]]))
    uv -= uv.mean(axis=0)
    # Put the long axis toward the top of the image in every region.
    direction = uv.T @ (p[:,0]-p[:,0].mean())
    u,v=unit(direction)
    uv=uv @ np.array([[v,u],[-u,v]])
    a,b,c=p[tri].transpose(1,0,2)
    area = np.linalg.norm(np.cross(b-a,c-a),axis=1).sum()
    a,b,c=uv[tri].transpose(1,0,2)
    tex = np.abs((b[:,0]-a[:,0])*(c[:,1]-a[:,1])-(b[:,1]-a[:,1])*(c[:,0]-a[:,0])).sum()
    uv *= np.sqrt(area/tex)
    if relax:
        uv=_relax(p,tri,uv,[0],8)
    if physical:
        # Use a bounding-box anchor so a higher density at a seam does not
        # shift the grain across the whole piece when switching mesh levels.
        return uv-.5*(uv.max(axis=0)+uv.min(axis=0))
    # Leave 3 mm of padding around every island in the local hand tile.
    if region<2:
        low, size = np.array([204*region,0]),np.array([204,166])
    else:
        digit = (region-2)//2
        low, size = np.array([76*digit,166+121*(region%2)]), np.array([76 if digit<4 else 104,121])
    span = np.ptp(uv,axis=0)
    uv -= .5*(uv.max(axis=0)+uv.min(axis=0))
    uv *= min(1.,np.min((size-6)/span))
    uv += low+size*.5
    return uv/408.


def palm_chart(p,tri,region):
    """Constrain all edges along the arm join, including the paired seam.

    Each side uses outward +X geometry before reflection. Reversing winding
    on the right preserves exactly the UV orientation of its mirrored arm.
    """
    import igl
    ring=np.flatnonzero(p[:,0]==698.)
    angle=np.arctan2((1448.-p[ring,2])/31.,(-58.-p[ring,1])/39.)
    phi=(angle-.5*np.pi)%(2.*np.pi)
    if region==12:
        phi[phi<1.e-7]=2.*np.pi
    else:
        phi[phi>2.*np.pi-1.e-7]=0.
    uv=np.zeros((len(ring),2))
    uv[:,0]=phi*(221./(2.*np.pi))
    result,_=igl.lscm(np.ascontiguousarray(p,dtype=float),
                      np.ascontiguousarray(tri,dtype=np.int64),ring,uv)
    return _relax(p,tri,result,ring,14)/128.
