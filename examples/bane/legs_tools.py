"""Cut pieces, stitched edges, and hardware for the trouser and boot patterns."""
from __future__ import annotations
from collections import defaultdict

import numpy as np

from frame import DETAIL
from legs import _faces, _orient
from legs_uv import TILE, pattern, planar, relax, vertex_normals
from surface import Part


def unit(v):
    return v/np.maximum(np.linalg.norm(v, axis=-1, keepdims=True), 1e-12)


def grid(cols, rows):
    return np.meshgrid(np.linspace(-1., 1., cols), np.linspace(0., 1., rows))


def perimeter(p):
    return np.concatenate([p[0, :-1], p[:-1, -1], p[-1, :0:-1], p[:0:-1, 0]])


def combine(parts):
    vertices, faces = [], []
    start = 0
    for v, f in parts:
        vertices.append(v)
        faces.append(f+start)
        start += len(v)
    return np.vstack(vertices), np.vstack(faces).astype(np.int32)


def wall(outer, inner):
    """The side edge between two clockwise loops, sharing their exact rim."""
    return np.vstack([outer, inner]), _faces(2,len(outer))[:, ::-1]


def panel(p, lining=None, *, lined=False):
    """Open-backed fabric over existing cloth, with a real turned edge."""
    top = p.reshape(-1, 3), _faces(*p.shape[:2], wrap=False)
    if lining is None:
        return top
    pieces = [top]
    if lined:
        pieces.append((lining.reshape(-1,3),top[1][:,::-1]))
    for index in ((0,slice(None)),(slice(None),-1),(-1,slice(None,None,-1)),(slice(None,None,-1),0)):
        face = p[index]
        pieces.append((np.vstack([face, lining[index]]), _faces(2,len(face),wrap=False)[:,::-1]))
    return combine(pieces)


def fabric_uv(grid_points):
    """Flatten a rectangular cut piece on the grain in millimetres."""
    return pattern(grid_points,grid_points.shape[1]//2,taper=False).reshape(-1,2)


def leather(p, lining=None, *, lined=False, fitted=False):
    """A textile or hide panel with independent edge charts at a 128 mm repeat."""
    v,f = panel(p,lining,lined=lined)
    def surface_chart(grid_points):
        base=fabric_uv(grid_points)
        if fitted:
            base=relax(grid_points.reshape(-1,3),_faces(*grid_points.shape[:2],wrap=False),base)
        return base
    charts=[surface_chart(p)]
    if lining is not None:
        if lined:
            charts.append(surface_chart(lining))
        for index in ((0,slice(None)),(slice(None),-1),(-1,slice(None,None,-1)),(slice(None,None,-1),0)):
            charts.append(fabric_uv(np.stack([p[index],lining[index]])))
    return v,f,np.vstack(charts)/TILE


def rounded(width, height, radius, samples):
    """Rounded rectangular wire loop in its local plane, clockwise from upper right."""
    a = np.linspace(np.pi*.5, 0., samples)
    return np.vstack([
        np.stack([(width*.5-radius)*sx+radius*np.cos(a-j*np.pi*.5),
                  (height*.5-radius)*sy+radius*np.sin(a-j*np.pi*.5)],-1)
        for j,(sx,sy) in enumerate([(1,1),(1,-1),(-1,-1),(-1,1)])
    ])


def pipe(curve, radius, count, closed=False, *, reference=None, oval=1.):
    """Transport a section along a bent lace, a stitched edge or a wire loop."""
    p = np.asarray(curve)
    step = np.roll(p,-1,axis=0)-p
    prev = np.roll(step,1,axis=0)
    if not closed:
        prev[0], step[-1] = step[0], prev[-1]
    corners = np.sum(unit(step)*unit(prev),axis=1) < .64
    if np.isscalar(radius) and np.any(corners):
        # Soften the direction change at a folded corner. The trim stays on
        # its panel and never doubles back across a sharp corner.
        distance = np.minimum(3.3*radius,.38*np.minimum(np.linalg.norm(step,axis=1),
                                                        np.linalg.norm(prev,axis=1)))
        into = -unit(prev)*distance[:,None]
        out = unit(step)*distance[:,None]
        positions = []
        for i,point in enumerate(p):
            if corners[i]:
                positions.extend([point+into[i], point+.25*(into[i]+out[i]),point+out[i]])
            else:
                positions.append(point)
        p = np.asarray(positions)
        step = np.roll(p,-1,axis=0)-p
        prev = np.roll(step,1,axis=0)
        if not closed:
            prev[0], step[-1] = step[0], prev[-1]
    tangent = unit(unit(step)+unit(prev))
    if reference is None:
        # A least-squares normal gives a stable frame around planar hardware.
        _, _, vec = np.linalg.svd(tangent, full_matrices=False)
        reference = vec[-1]
    ex = np.zeros_like(tangent)
    ex[0] = unit(np.cross(tangent[0], reference))
    # Double reflection about the angular bisector transports each section
    # without a sudden twist where the curve leaves its best fitting plane.
    bisector = unit(tangent+np.roll(tangent,1,axis=0))
    for i in range(1,len(tangent)):
        ex[i] = ex[i-1]-2.*bisector[i]*np.dot(ex[i-1], bisector[i])
    ey = np.cross(tangent,ex)
    if closed:
        final = ex[-1]-2.*bisector[0]*np.dot(ex[-1],bisector[0])
        arc = np.arctan2(final@ey[0],final@ex[0])
        turn = -arc*np.arange(len(p))[:,None]/len(p)
        ex = ex*np.cos(turn)+ey*np.sin(turn)
        ey = np.cross(tangent,ex)
    corner = np.linalg.norm(unit(step)-unit(prev),axis=1)
    space = np.minimum(np.linalg.norm(step,axis=1),np.linalg.norm(prev,axis=1))
    radius = np.minimum(radius,.82*space/(corner+.001))
    arc = np.arange(count)*(np.pi*2/count)
    points = p[:,None] + np.asarray(radius)[...,None,None]*(
        ex[:,None]*np.cos(arc)[:,None] + ey[:,None]*np.sin(arc)[:,None]*oval)
    if closed:
        f = _faces(len(p)+1,count)[:,::-1] % (len(p)*count)
    else:
        f = _faces(len(p),count)[:,::-1]
    # Open the tube along its length. Preserve the same normal on both
    # sides of that cut and around the return of a closed stitch.
    n=vertex_normals(points.reshape(-1,3),f)
    ids=np.arange(len(n)).reshape(len(p),count)
    ids=np.column_stack([ids,ids[:,0]])
    if closed:
        ids=np.vstack([ids,ids[0]])
    open_grid=points.reshape(-1,3)[ids]
    uv=fabric_uv(open_grid)/TILE
    indices=_faces(*ids.shape,wrap=False)[:,::-1]
    return open_grid.reshape(-1,3), indices, uv, n[ids.ravel()]


class Pieces:
    """Keep a stable key for each assembly and material across resolutions."""
    def __init__(self, detail, sign):
        self.detail = detail
        self.i = DETAIL.index(detail)
        self.sign = sign
        self.items = defaultdict(list)

    def n(self, study, game, master, mid, far):
        return (study, game, master, mid, far)[self.i]

    def add(self, key, group, material, mesh):
        self.items[key, group, material].append(mesh)

    def parts(self):
        suffix = '_l' if self.sign > 0 else '_r'
        parts=[]
        for (key,group,material),items in self.items.items():
            uv = np.vstack([i[2] for i in items]) if len(items[0])>=3 else None
            normals = None
            if len(items[0])==4:
                normals=np.vstack([i[3] for i in items])*[self.sign,1.,1.]
            shape = combine([i[:2] for i in items])
            part=Part('legs_'+key+suffix,group,material,*_orient(*shape,self.sign),uv=uv,normals=normals)
            parts.append(part if uv is not None else planar(part))
        return parts
