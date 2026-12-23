"""Pattern charts for a physical 128 mm repeat, with welded shading at cuts."""
from __future__ import annotations

import numpy as np
from scipy.ndimage import gaussian_filter1d
from scipy.sparse import coo_matrix
from scipy.sparse.linalg import factorized

from legs import _faces


TILE=128.


def relax(points,faces,initial,steps=16):
    """Unroll one irregular pattern on the millimetre grid.

    Flatten each triangle by its three measured side lengths. Alternate an
    in-plane rotation per triangle and a shared-vertex least squares solve.
    Relative edge errors are weighted by the area of the pattern they affect.
    The first vertex fixes translation. The initial grain sets orientation.
    """
    a,b,c=points[faces.T]
    side=np.linalg.norm(b-a,axis=1)
    along=((b-a)*(c-a)).sum(1)/side
    across=np.linalg.norm(np.cross(b-a,c-a),axis=1)/side
    # _faces traverses a rectangle clockwise in image coordinates.
    flat=np.stack([0.*side,side,along-1j*across],axis=1)
    delta=np.roll(flat,-1,axis=1)-flat
    w=(side*across)[:,None]/(np.abs(delta)**2)
    start=faces.ravel()
    end=np.roll(faces,-1,axis=1).ravel()
    rows=np.r_[start,end,end,start]
    cols=np.r_[start,end,start,end]
    weight=w.ravel()
    m=coo_matrix((np.r_[weight,weight,-weight,-weight],(rows,cols)),
                 shape=(len(points),len(points))).tocsc()
    solve=factorized(m[1:,1:])
    origin=initial[0]
    value=initial[:,0]+1j*initial[:,1]
    value-=value[0]
    for _ in range(steps):
        direction=(value[end]-value[start]).reshape(-1,3)
        turn=(w*direction*delta.conj()).sum(1)
        turn/=np.maximum(1.e-12,np.abs(turn))
        target=(w*delta*turn[:,None]).ravel()
        rhs=np.zeros(len(points),complex)
        np.add.at(rhs,start,-target)
        np.add.at(rhs,end,target)
        value[1:]=solve(rhs[1:].real)+1j*solve(rhs[1:].imag)
    a,b,c=value[faces.T]
    if np.any(((b-a).conj()*(c-a)).imag>=-1.e-9):
        # Keep the guaranteed one-to-one chart if this cut folds in two.
        return initial
    return np.column_stack([value.real,value.imag])+origin


def vertex_normals(v,f):
    """Use the complete uncut surface for normals at material boundaries."""
    a,b,c=v[f.T]
    area=np.cross(b-a,c-a)
    n=np.zeros_like(v)
    for k in range(3):
        np.add.at(n,f[:,k],area)
    return n/np.maximum(np.linalg.norm(n,axis=1,keepdims=True),1.e-14)


def chart(part,uv):
    """Split a shared position only when two corners need different UVs."""
    uv=uv.reshape(-1,2)/TILE
    index=part.faces.reshape(-1)
    key=np.column_stack([index,np.rint(uv*1.e8).astype(np.int64)])
    _,keep,order=np.unique(key,axis=0,return_index=True,return_inverse=True)
    original=index[keep]
    if part.normals is None:
        part.normals=vertex_normals(part.vertices,part.faces)
    part.normals=part.normals[original]
    part.vertices=part.vertices[original]
    part.uv=uv[keep]
    part.faces=order.reshape(-1,3).astype(np.int32)
    if part.colors is not None:
        part.colors=part.colors[original]
    return part


def planar(part):
    """Hard material cuts on the dominant faces of the tread and hardware."""
    xyz=part.vertices[part.faces]
    a,b,c=xyz.transpose(1,0,2)
    n=np.cross(b-a,c-a)
    d=np.argmax(np.abs(n),axis=1)
    orient=np.sign(n[np.arange(len(n)),d])
    u=(d+1)%3
    v=(d+2)%3
    j=np.arange(len(n))
    uv=np.stack([xyz[j,:,u],xyz[j,:,v]*orient[:,None]],axis=-1)
    return chart(part,uv)


def pattern(grid,anchor=0,*,taper=True):
    """Measure the sewing lines and lay each pattern on a straight grain.

    Smooth variation in the width of a cut while leaving the textile free
    to stretch locally over every small bend, wrinkle and compression fold.
    """
    span=np.linalg.norm(np.diff(grid,axis=1),axis=-1)
    drop=np.linalg.norm(np.diff(grid,axis=0),axis=-1).mean(axis=1)
    if taper:
        sigma=np.clip(28./max(.25,drop.mean()),.6,max(.6,len(grid)*.12))
        span=gaussian_filter1d(span,sigma,axis=0,mode='nearest')
    else:
        span=np.broadcast_to(span.mean(0),span.shape)
    x=np.column_stack([np.zeros(len(grid)),np.cumsum(span,axis=1)])
    x-=x[:,[anchor]]
    y=np.broadcast_to(np.r_[0.,np.cumsum(drop)][:,None],x.shape)
    return np.stack([x,y],axis=-1)


def cut_rows(points,sign,*,closed,edges=(),level=0.,shift=0.):
    """Per-corner UVs for the same ordered triangles as the original grid.

    The cut may cross column zero of a closed tube. Set the lateral edge
    to u=0 so the unrolled front and back have comparable thread spacing.
    """
    m,n=points.shape[:2]
    count=n if closed else n-1
    side=(3*n//8) if closed else count//2
    if not edges:
        edges=(side-n//2,side,side+n//2) if closed else (0,side,count)
    uv=np.empty((m-1,count,2,3,2))
    bottom=level
    for k,(a,b) in enumerate(zip(edges,edges[1:])):
        cols=np.arange(a,b+1)%n
        p=points[:,cols]
        anchor=len(cols)//2 if len(edges)==2 else (-1 if k==0 else 0)
        coords=pattern(p,anchor=anchor)
        coords[...,0]+=shift
        coords[...,1]+=level
        bottom=coords[-1,0,1]
        faces=_faces(m,len(cols),wrap=False)
        values=coords.reshape(-1,2)[faces].reshape(m-1,len(cols)-1,2,3,2)
        uv[:,cols[:-1]]=values
    uv=uv.reshape(-1,3,2)
    return (uv if sign>0 else uv[:,::-1]),bottom


def yoke_and_legs(top,tube,sign):
    """Place the dart at the fly, the side seam and the inside of each leg."""
    shift=19.+sign*13.
    waist,level=cut_rows(top,sign,closed=False,shift=shift)
    leg,_=cut_rows(tube,sign,closed=True,level=level,shift=shift)
    return [waist,leg]


def calf(part,rings,angles,sign):
    """One medial cut. Aim the centre of the grain along the tibia."""
    cols=rings.shape[1]
    start=int(np.argmin(np.sin(angles)))
    # The shared angular coordinate starts inside the thigh, increasing
    # toward the outer calf. The cut is at the inside of the ankle.
    uv,_=cut_rows(rings,sign,closed=True,edges=(start,start+cols),shift=sign*31.)
    return chart(part,uv)
