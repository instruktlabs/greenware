"""Common weight field for the underlayer, trousers and footwear.

Joint axes and positions are world aligned in the rest pose. Weights depend
on the three-dimensional rest point, including on separately sewn panels,
so a material seam does not acquire two different animation histories.
"""
from __future__ import annotations

import numpy as np

from frame import JOINTS
from legs_anatomy import ramp


def _ease(z, top, bottom, edge=.16, finish=None):
    """Short eased tails on a nearly linear region for the compression side."""
    t=np.clip((z-top)/(bottom-top),0.,1.)
    finish=edge if finish is None else finish
    rate=1./(1.-.5*(edge+finish))
    a=np.where(t<edge,.5*t*t/edge,t-.5*edge)
    return np.where(t>1.-finish,1.-.5*(1.-t)**2*rate/finish,a*rate)


def field(vertices):
    x,y,z=vertices.T
    ax=np.abs(x)
    hx,hy,hz=JOINTS['left_upper_leg']
    kx,ky,kz=JOINTS['left_lower_leg']
    px,py,pz=JOINTS['left_foot']
    tx,ty,tz=JOINTS['left_toes']

    # The half angle carries the hip fold, keeping each half of the
    # rotation on its own side of the crease. Keep the front flexible.
    anterior=ramp(y,hy+90.,hy-68.)
    lift=11.*ramp(ax,20.,101.)*anterior
    mid=hz-38.-26.*anterior+lift
    leg=_ease(z,hz+84.,mid,.12,.056)
    # Keep some support under the fastener instead of letting the upper
    # placket fold back on itself in a combined spine and hip bend.
    leg*=1.-.107*anterior*ramp(z,931.,1047.)
    # Allow the flap and its lining to fold together as the hip closes.
    # Carry the remaining rotation onto the main panel below its opening.
    floor=hz-150.-92.*anterior+.3*lift
    flap=.23*anterior
    thigh=((1.-flap)*_ease(z,mid,floor,.062,.205)
           +flap*_ease(z,mid-89.*anterior,floor,.18,.2))
    # Anchor the middle of the quadriceps to the femur. A longer tail
    # on the weight transition keeps the front of the thigh rounded.
    support=_ease(z,mid,hz-150.-107.*anterior+1.72*lift,.055,.151+.301*anterior)
    thigh+=.58*(support-thigh)
    # Separate thighs below the inside bridge. Through the gusset both
    # thighs contribute to the common stretch of the cloth.
    span=5.+97.*ramp(z,629.,871.)
    left=ramp(x,-span,span)
    # Bond the compressed top to the lower edge of the stacked belt.
    # Keep the exact .55/.45 pair on the shared torso contact loop.
    rear=ramp(z,991.,1056.)
    spine=.55*(rear+anterior*(_ease(z,994.,1067.,.25,.125)-rear))
    pelvis=(1.-leg)*(1.-spine)

    # Roll the anterior patch around the patella. An auxiliary pivot turns
    # through half of the relative angle, so the ribbed kneecap need not
    # cave inward at the bottom of a crouch. Leave space to compress behind.
    front=ramp(y,ky+56.,ky-61.)
    pad=.94*front
    above=pad*_ease(z,kz+55.,kz+154.,.22)
    below=pad*_ease(z,kz-65.,kz-160.,.22)
    roll=pad-above-below
    back=ramp(y,ky-9.,ky+84.)
    bend=(1.-pad)*_ease(z,kz+116.+56.*back,kz-119.-53.*back,.08)+below
    # Flatten the transfer behind the knee. A single 255th of rotation
    # here travels almost as far as a row of the compressed master cloth.
    bend+=back*.36*(.5-bend)*np.exp(-((z-kz)/71.)**2)*4.*bend*(1.-bend)
    # By the inner thigh, finish the knee blend before transferring mass
    # to the other leg at the gusset.
    reach=1.-ramp(z,kz+83.,kz+147.)*ramp(ax,span+38.,span+1.)
    roll*=reach
    bend*=reach
    # Stiff heel, flexible boot shaft, forefoot rolling over the toe joint.
    step=np.hypot(tx-px,ty-py)
    along=((ax-px)*(tx-px)+(y-py)*(ty-py))/step
    ankle=_ease(z,pz+146.,pz-4.)
    toes=ramp(along,step-36.,step+38.)*ramp(z,tz+91.,tz+43.)

    weights={'hips':pelvis,'spine':spine}
    for side,share in (('left',left),('right',1.-left)):
        weights['hip_roll_'+side]=share*(leg-thigh)*(1.-spine)
        mass=share*thigh*(1.-spine)
        weights[side+'_upper_leg']=mass*np.maximum(0.,1.-bend-roll)
        weights['knee_roll_'+side]=mass*roll
        weights[side+'_lower_leg']=mass*bend*(1.-ankle)
        weights[side+'_foot']=mass*bend*ankle*(1.-toes)
        weights[side+'_toes']=mass*bend*ankle*toes
    return {bone:w for bone,w in weights.items() if np.any(w>0)}


def prepare(parts):
    """Attach the rest field to just the legs in a complete character assembly."""
    for p in parts:
        if not p.key.startswith('legs_'):
            continue
        vertices=np.asarray(p.vertices,float)
        if p.key in ('legs_waist_clasp_l','legs_waist_pin_l'):
            # The cast loop and its pin share one rigid attachment at the web.
            vertices=np.broadcast_to([0.,-205.,1042.],vertices.shape)
        p.weights=field(vertices)
        values=np.array(list(p.weights.values()))
        if (values<0.).any() or np.max(np.sum(values>0.,axis=0))>4:
            raise ValueError(f'Invalid influence set on {p.key}')
        if not np.allclose(values.sum(axis=0),1.,rtol=0.,atol=1e-11):
            raise ValueError(f'Open skin weights on {p.key}')
