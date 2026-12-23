"""One frame and material registry at the Greenware boundary."""
from importlib import import_module
import numpy as np
from greenware import Asset, mesh
from surface import Part, SWATCH

MODULES = ('torso','legs','portrait','hands')

def collect(p):
    names = MODULES if p.section == 'all' else p.section.split(',')
    pieces=[]
    for name in names:
        if name not in MODULES:
            raise ValueError(f"Unknown section {name}. Choose from {MODULES}")
        module=import_module(name)
        pieces.extend(module.anatomy('game'))
        if p.wardrobe:
            pieces.extend(module.costume('game'))
    keys=set()
    for q in pieces:
        if q.key in keys:
            raise ValueError(f"Repeated piece {q.key}")
        keys.add(q.key)
        q.vertices=np.asarray(q.vertices,dtype=float)
        q.faces=np.asarray(q.faces,dtype=np.int32)
        if q.faces.ndim!=2 or q.faces.shape[1]!=3 or q.vertices.ndim!=2 or q.vertices.shape[1]!=3:
            raise ValueError(f"{q.key} needs Nx3 and Mx3, got {q.vertices.shape} and {q.faces.shape}")
        if not np.isfinite(q.vertices).all() or q.faces.min()<0 or q.faces.max()>=len(q.vertices):
            raise ValueError(f"{q.key} invalid vertex or index")
    from physique import fitted
    return fitted(pieces)

def build_asset(p):
    parts=collect(p)
    a=Asset("bane")
    if p.finish=='pbr':
        from finish import prepare,register
        parts=prepare(parts)
        if not p.rigged:
            register(a,parts)
    elif p.finish=='study':
        for m in sorted({q.material for q in parts}):
            base,rough,metal=SWATCH[m]
            a.material(m,base_color=base,roughness=rough,metallic=metal)
    else:
        raise ValueError(f"Choose study or pbr. Got {p.finish}")
    if p.rigged:
        import figure_rig
        figure_rig.register(a,parts,atlas=p.finish=='pbr')
        return a
    for q in parts:
        try:
            shape=mesh(q.vertices*.001,q.faces,uv0=q.uv,normals=q.normals,colors=q.colors,
                       two_sided=q.two_sided)
            a.part(shape,group=q.group,key=q.key,material=q.material)
        except Exception as ex:
            raise ValueError(f"Mesh {q.key}. {ex}") from ex
    return a
