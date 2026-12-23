"""Apply the physical charts after fitting and before skinning or reduction."""
from dataclasses import replace
from zlib import crc32

import numpy as np

import hands_leather
import hands_skin
import legs_finish
import legs_materials
import portrait_eye
import portrait_finishes
import portrait_skin
import vest_fabric
from portrait_planes import scar_mask
from surface import SWATCH
from torso import arm_veins, g, ease


def body_chart(p):
    """Preserve the shared normals at the sleeve root and the inside seams."""
    start=0
    old=[]
    cuts=[]
    uv=[]
    n=0
    for patch,(end,coords) in enumerate(p.charts):
        f=p.faces[start:end]
        raw=coords[f,0]
        wrap=(np.ptp(raw,axis=1)>.5)[:,None]&(raw<.5)
        code,inverse=np.unique((2*f+wrap).ravel(),return_inverse=True)
        idx=code//2
        u,t=coords[idx].T
        # Equal material phase on the two lips of the opening. Integer
        # repeats across a circle avoid a discontinuous pore pattern.
        if patch:
            circumference=3.*128.
            turn=(u+code%2-.5)
            # Ease the wrist smoothly into a 221 mm circumference. Seam is
            # on the underside. Keep the map close to the metacarpal scale.
            size=1.-.425*ease((t+220.)/220.)
            dx=circumference*(turn+(size-1.)*np.sin(2*np.pi*turn)/(2*np.pi))
            dx+=.5*circumference
        else:
            dx=(u+code%2)*8.*128.
        uv.append(np.column_stack((dx,t))/128.)
        old.append(idx)
        cuts.append(inverse.reshape(-1,3)+n)
        n+=len(idx)
        start=end
    idx=np.concatenate(old)
    x,y,z=p.vertices.T
    vein=arm_veins(p.vertices)[1]
    scar=scar_mask(x,y,z)
    elbow=g(abs(x),455.,46.)*ease((y+85.)/77.)
    upper=g(abs(x),232.,92.)*g(z,1508.,86.)
    warmth=(.11*elbow+.057*upper)
    # Thin skin around the interior elbow. Differently tanned outer
    # arms, blue-green vessels and the reddish healed neck scar.
    sun=ease((abs(x)-157.)/133.)*ease((695.-abs(x))/43.)*ease((z-1386.)/124.)
    mottling=np.sin(.057*x+.021*y)*np.sin(.071*z-.032*y)+.46*np.cos(.143*x+.098*z-.052*y)
    tone=ease((abs(x)-190.)/90.)*ease((695.-abs(x))/44.)
    col=1.-vein[:,None]*np.array([.174,.069,.022])
    col-=sun[:,None]*np.array([.103,.169,.187])
    col-=(tone*(.055+.036*mottling))[:,None]*[.95,1.24,1.31]
    col-=warmth[:,None]*np.array([.15,.92,.83])
    col-=scar[:,None]*np.array([0.,.135,.106])
    return replace(p,vertices=p.vertices[idx],faces=np.vstack(cuts),
                   normals=p.normals[idx],uv=np.vstack(uv),colors=np.clip(col[idx],0.,1.))


def prepare(parts):
    parts=portrait_skin.prepare(portrait_finishes.prepare(parts))
    legs_finish.dress([p for p in parts if p.key.startswith('legs_')])
    answer=[]
    for q in parts:
        if q.key=='torso_upper':
            q=body_chart(q)
        elif q.key.startswith(('vest_','harness_','belt_')):
            shift=np.random.default_rng(crc32(q.key.encode())).uniform(.02,.98,2)
            q.uv=q.uv*(100./128.)+shift
            vest_fabric.dress(q)
        if q.uv is None:
            raise ValueError('Missing material chart '+q.key)
        answer.append(q)
    return answer


def recipes(m,detail='game'):
    big=detail=='master'
    n=1024 if big else 512
    if m=='face_skin':
        return portrait_skin.material_kwargs(3072 if big else 1536,surface_detail=True)
    if m in ('iris','sclera'):
        return portrait_eye.material_kwargs(m,512 if big else 384)
    if m in portrait_finishes.RECIPES:
        return portrait_finishes.material_kwargs(m,n,surface_detail=True)
    if m in hands_leather.RECIPES:
        maps=hands_leather.leather_maps(n,hide=m)
    elif m=='skin':
        maps=hands_skin.skin_maps(1280 if big else 768)
        shade=maps['base'].astype(np.float32)-[196.,139.,114.]
        maps['base']=np.clip(shade*1.61+[192.,135.,111.],0,255).astype(np.uint8)
        maps['orm'][...,1]=np.clip(maps['orm'][...,1]*1.44-54.,78,194).astype(np.uint8)
    elif m=='nail':
        maps=hands_skin.nail_maps(256 if big else 128)
    elif m in legs_materials.RECIPES:
        maps=legs_materials.maps(m,n)
    elif m in vest_fabric.RECIPES:
        maps=vest_fabric.maps(m,n)
    else:
        base,rough,metal=SWATCH[m]
        return dict(base_color=base,roughness=.14 if m=='pupil' else rough,metallic=metal)
    return dict(base_color='#ffffff',roughness=1.,metallic=0.,base_map=maps['base'],
                mr_map=maps['orm'],normal_map=maps['normal'],occlusion_map=maps['orm'],
                normal_scale=1.41 if m=='skin' else .93,occlusion_strength=.82)


def register(a,parts):
    for m in sorted({q.material for q in parts}):
        a.material(m,**recipes(m))
