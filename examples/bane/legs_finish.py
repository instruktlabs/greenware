"""Rest-position wear and pigment. No light or viewing direction is baked."""
from __future__ import annotations

import numpy as np
from scipy.spatial import cKDTree

from legs_anatomy import bell, ramp


def _lip(points):
    """Measure distance to the sewn rim where face and edge charts meet."""
    vertices,counts=np.unique(points,axis=0,return_counts=True)
    boundary=vertices[counts>1]
    if len(boundary)==0:
        return np.zeros(len(points))
    distance=cKDTree(boundary).query(points)[0]
    return bell(distance,0.,5.2)


def _abrasion(p):
    """Laundering wears the sharp bends first. Use local convexity in mm."""
    v=p.vertices
    if p.normals is None:
        from legs_uv import vertex_normals
        n=vertex_normals(v,p.faces)
    else:
        n=p.normals
    a=p.faces.ravel()
    b=np.roll(p.faces,-1,axis=1).ravel()
    d=v[a]-v[b]
    length=np.maximum(.5,np.linalg.norm(d,axis=1))
    turn=(d*(n[a]-n[b])).sum(1)/(length*length)
    count=np.bincount(a,minlength=len(v))+np.bincount(b,minlength=len(v))
    value=(np.bincount(a,turn,minlength=len(v))+np.bincount(b,turn,minlength=len(v)))/count
    return ramp(value,.010,.074)


def _fabric(p,x,y,z,ax):
    # The knees rub into the ground and a little dust catches on the
    # lower front of each shin. Cloth under a flap retains more dye.
    leg=ax-160.
    front=ramp(y,-42.,-114.)
    dust=(.71*bell(z,444.+leg*.29,45.)*front*bell(leg,-1.,38.)
          +.47*bell(z,336.-leg*.24,36.)*ramp(y,51.,3.)
          +.41*bell(z,380.-leg*.12,33.)*ramp(y,22.,82.))
    dust*=.76+.16*np.sin(z*.097+x*.19)*np.cos(y*.31)+.12*np.sin(.21*y+.017*x)
    # A narrow clay smear skips across the raised folds above each pad.
    s=np.sign(x)
    track=(z-631.+.23*leg-.22*leg*s-5.*s)
    mud=(.63*bell(leg,-35.*s,19.)*bell(track,1.,8.)
         +.49*bell(leg,-22.*s,23.)*bell(track,14.,5.6)
         +.34*bell(leg,-26.*s,6.5)*bell(track,-19.,25.)
         +.47*bell(leg,21.*s,12.)*bell(track,-8.,8.))
    dust+=mud*front*(.66+.31*np.sin(.15*z-.22*x)+.16*np.cos(.21*y+.42*x))
    key=p.key
    if key=='legs_trousers':
        tone=(.754+.088*bell(z,928.,69.)*ramp(ax,58.,182.)
              -.099*bell(z,1044.,19.)+.069*bell(z,284.,16.)
              -.092*bell(z,821.,109.)*ramp(ax,121.,202.))
    elif 'seams' in key or 'piping' in key:
        tone=.955+.036*np.sin(.17*z+.21*x)
    else:
        tone=.724+.189*_lip(p.vertices)
        if '_cargo_' in key or key.startswith('legs_cargo'):
            tone-=.148*bell(z,860.,25.)
            tone+=.08*bell(z,715.+x*.12,48.)*front
        if 'waist' in key:
            tone-=.067
        if 'small_welts' in key:
            tone=.43+.36*_lip(p.vertices)
        if 'flap' in key:
            tone+=.029
    if key=='legs_trousers' or 'flap' in key or 'cargo' in key or 'fly' in key:
        older=(.75+.21*np.sin(.067*z+.058*y-.033*x)+.13*np.cos(.117*x+.146*z))
        tone+=older*_abrasion(p)*(.127 if key=='legs_trousers' else .176)
    tone+=.035*np.sin(z*.021+.009*x)*np.cos(y*.028-x*.012)
    return tone[...,None]+dust[...,None]*[.437,.268,.109]


def dress(parts):
    """Localise abrasion independent of chart cuts and tessellation."""
    for p in parts:
        x,y,z=p.vertices.T
        ax=np.abs(x)
        if p.material in ('trousers','pocket'):
            colour=_fabric(p,x,y,z,ax)
        elif p.material=='thread':
            colour=(.326+.05*np.sin(z*.17+y*.08))[:,None]*[1.,1.2,1.89]
        elif p.material=='knee':
            # The raised ribs see repeated compression. Around the binding
            # and down in their channels the finish remains much darker.
            exposed=bell(z,523.,49.)*bell(ax,178.,39.)
            if 'binding' in p.key:
                exposed*=.32
            colour=(.687+.253*exposed)[:,None]*[1.,.995,.982]
        elif p.material=='boot':
            # The toe, lateral crease and heel counter pick up the most wear.
            edge=0. if 'upper' in p.key else .10*_lip(p.vertices)
            scuff=.22*ramp(y,-135.,-214.)+.103*ramp(y,29.,79.)*ramp(z,151.,61.)
            exposed=np.clip(.852+edge+scuff,0.,1.)
            colour=exposed[:,None]*[1.,1.,.99]
        elif p.material=='sole':
            colour=(.71+.21*ramp(z,3.,25.)+.064*ramp(y,-135.,-208.))[:,None]*[1.,.996,.986]
        elif p.material=='lace':
            seam='binding' in p.key or 'roll' in p.key
            colour=(.72+.19*ramp(z,72.,221.)+(.072 if seam else 0.))[:,None]*[1.,.989,.964]
        else:
            continue
        p.colors=np.clip(colour,0.,1.).astype(np.float32)
    return parts
