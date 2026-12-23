"""Remove triangles that do not show, piece by piece, after every weight is set.

reduction_data.py lists the triangles to keep for each piece. The list was worked out from the finished figure in
its poses, so it can follow the outline closely. It fits a piece only while that piece has the same triangles. A
piece you have changed keeps all of its triangles, and the build says which. Nothing else needs doing.
"""
from base64 import b85decode
from dataclasses import replace
from hashlib import sha256
from io import BytesIO
import zlib

import numpy as np


def layout(q):
    """A name for the piece's triangles. Moving its points does not change it."""
    h=sha256(f'{len(q.vertices)}|'.encode())
    h.update(np.asarray(q.faces,dtype='<u4',order='C').tobytes())
    return h.hexdigest()[:16]


def directions(q):
    """Shading directions measured on the full surface, so the reduced piece still looks like it."""
    if q.normals is not None:return q.normals
    from greenware.draw.freeform import compute_normals_with_map
    return compute_normals_with_map(q.vertices*.001,q.faces)[1]


def gather(q,faces):
    """The same piece with only these triangles, and every value of the points they use."""
    ids,tri=np.unique(faces,return_inverse=True)
    def take(a):
        return None if a is None else a[ids]
    part=replace(q,vertices=take(q.vertices),faces=tri.reshape(-1,3).astype(q.faces.dtype),
                 normals=take(directions(q)),uv=take(q.uv),colors=take(q.colors),
                 weights={k:take(w) for k,w in q.weights.items()})
    for field in ('chart_mm','wear'):
        a=getattr(q,field,None)
        if isinstance(a,np.ndarray) and len(a)==len(q.vertices):
            setattr(part,field,take(a))
    return part


def plan():
    from reduction_data import KEEP
    return {key:(name,np.load(BytesIO(zlib.decompress(b85decode(text))),allow_pickle=False))
            for key,(name,text) in KEEP.items()}


def apply(parts):
    keep=plan()
    full=[q.key for q in parts if q.key in keep and layout(q)!=keep[q.key][0]]
    if full:
        print('Kept every triangle of changed pieces: '+', '.join(full))
    return [gather(q,keep[q.key][1]) if q.key in keep and q.key not in full else q for q in parts]
