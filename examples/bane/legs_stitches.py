"""Thread through a turned edge. Inset and stitch length are in millimetres."""
from __future__ import annotations
import numpy as np

from legs import _faces
from legs_tools import unit
from legs_uv import TILE


def _trace(piece, inset, redirected):
    # Use the actual triangle diagonal in the cut piece. An interpolated
    # curve on the analytic cloth can lie outside its coarser representation.
    rows, cols = piece.shape[:2]
    # The pose-aware cut can choose a different diagonal on each cargo
    # quad. Trace the chosen triangles before placing each thread.
    alt=np.zeros((rows-1,cols-1),bool)
    if redirected:
        from legs_flow import _rewire
        from surface import Part
        cut=_faces(rows,cols,wrap=False)
        patch=Part('trace','pockets','pocket',piece.reshape(-1,3),cut)
        _rewire(patch)
        alt=(patch.faces[::2,2]!=cut[::2,2]).reshape(rows-1,cols-1)
    dy, dx = np.gradient(piece, axis=(0, 1))
    normal = unit(np.cross(dy, dx))
    offsets = inset / np.array([np.linalg.norm(v, axis=2).mean() for v in (dy, dx)])
    a, b = offsets
    corners = np.array([[a,b], [a,cols-1-b], [rows-1-a,cols-1-b], [rows-1-a,b]])
    for start, stop in zip(corners, np.roll(corners, -1, axis=0)):
        # Intersect each row and diagonal, then sample equal physical lengths.
        axis = np.argmax(abs(stop-start))
        fixed = start[1-axis] % 1.
        lo,hi=sorted((start[axis],stop[axis]))
        knots=np.arange(int(lo),int(hi)+1)
        knots=np.unique(np.r_[lo,hi,knots,knots+fixed,knots+1.-fixed])
        knots=knots[(knots>=lo)&(knots<=hi)]
        knots=knots if stop[axis]>start[axis] else knots[::-1]
        pos=np.tile(start,(len(knots),1))
        pos[:,axis]=knots
        y,x=pos.T
        i,j = y.astype(int), x.astype(int)
        v,u = (y-i)[:,None], (x-j)[:,None]
        def sample(grid):
            p,q,r,s = grid[i,j],grid[i+1,j],grid[i,j+1],grid[i+1,j+1]
            plain=np.where(v+u<1., p+v*(q-p)+u*(r-p), s+(1.-v)*(r-s)+(1.-u)*(q-s))
            turned=np.where(v>u,p+v*(q-p)+u*(s-q),p+u*(r-p)+v*(s-r))
            return np.where(alt[i,j,None],turned,plain)
        yield sample(piece), unit(sample(normal))


def stitch(p, piece, *, flap=False, redirected=True):
    """Short, rounded bars entering the fabric, with sparse tacks at distance."""
    if p.i >= 3 and not flap:
        return
    n = p.n(4, 3, 5, 3, 3)
    m = p.n(3, 2, 5, 2, 2)
    pitch = 5.3
    r = .47
    top = np.linspace(-1., 1., n)
    side = np.linspace(-1., 1., m)
    for path, normal in _trace(piece, 5.2, redirected):
        arc = np.r_[0., np.cumsum(np.linalg.norm(np.diff(path, axis=0), axis=1))]
        count = int((arc[-1]-3.)/pitch)
        if count < 1:
            continue
        centres = arc[-1]*.5 + (np.arange(count)-.5*(count-1))*pitch
        if p.i == 4:
            centres = np.unique(centres[[0,-1]])
        ids = centres[:,None] + top[None,:]*2.07
        def sample(points):
            return np.stack([np.interp(ids,arc,v) for v in points.T],-1)
        stitch_line, up = sample(path), unit(sample(normal))
        across = unit(np.cross(up, np.gradient(stitch_line, axis=1)))
        width = r*(1.-.25*top**2)[:,None]*side[None,:]
        height = .49*(1.-top**2)[:,None] - .145*side[None,:]**2 - .04
        v = (stitch_line[:,:,None,:] + across[:,:,None,:]*width[...,None]
             + up[:,:,None,:]*height[...,None])
        faces = _faces(n,m,wrap=False)[None] + np.arange(len(ids))[:,None,None]*n*m
        uv = np.broadcast_to(np.stack(np.broadcast_arrays(ids[...,None],side*r),-1),v.shape[:-1]+(2,))
        p.add('topstitch','pockets','thread',
              (v.reshape(-1,3),faces.reshape(-1,3),uv.reshape(-1,2)/TILE))
