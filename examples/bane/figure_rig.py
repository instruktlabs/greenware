"""Bind the complete assembly. Every artist supplies weights in the same world space.

Bone +Z is the actual segment axis. Pose controls stay in world-aligned
rest axes, and are converted into each exported bone's rest frame.
"""
from dataclasses import dataclass
import numpy as np
from greenware import mesh
from greenware.author.bones import local_axes, ROLES
from frame import JOINTS, SIDES, SOCKETS
from hands import joints, tips, DIGITS, bends, bend_weights
from legs_weights import prepare as leg_weights
from vest_tools import unit, g, ease

@dataclass
class Link:
    name: str
    parent: str | None
    origin: np.ndarray
    tip: np.ndarray
    role: str | None
    axes: np.ndarray
    at: np.ndarray
    toward: np.ndarray

def gear():
    # Load-bearing webbing is sewn to the vest. These four pieces bend
    # below the retaining loops. Anchors are fitted rest positions, mm.
    for side,s in SIDES.items():
        yield ('tab_'+side,'chest',(s*85.,-261.,1399.),(s*54.,-242.,1289.))
        yield ('ribbon_'+side,'upper_chest',(s*110.,-248.,1522.),(s*97.,-265.,1453.-s*4.1))


def loose_field(q,w):
    """Exact shared fit at each keeper. Ease the freed strip onto a hinge."""
    tab=q.key in ('harness_tails','harness_tail_edges','harness_tail_thread')
    ribbon=q.key=='harness_red'
    if not (tab or ribbon):return w
    x,_,z=q.vertices.T
    blend=ease((1391.-z)/67.) if tab else ease((1517.-z)/40.)
    for key in w:w[key]*=1.-blend
    for side,s in SIDES.items():
        w[('tab_' if tab else 'ribbon_')+side]=(s*x>0.)*blend
    return w

def skeleton():
    pos={**JOINTS,**joints()}
    fingertips=tips()
    table={}
    def joint(name,parent,end,origin=None,role=None):
        # Convert a world pivot and tip into two parent-local vectors.
        a=np.array(pos[name] if origin is None else origin,float)
        b=np.array(pos[end] if isinstance(end,str) else end,float)
        if parent is None:
            at=a
            axes=np.eye(3)
        else:
            up=table[parent]
            axes=up.axes
            at=(a-up.origin)@axes
        toward=unit((b-a)@axes)
        if role is None and name in ROLES: role=name
        table[name]=Link(name,parent,a,b,role,axes @ np.asarray(local_axes(toward)).T,at,toward)
    joint('motion',None,(0,0,120),(0,0,0))
    joint('hips','motion','spine')
    joint('spine','hips','chest')
    joint('chest','spine','upper_chest')
    joint('upper_chest','chest','neck')
    joint('neck','upper_chest','head')
    joint('head','neck',(0,-51,1868))
    for side,s in SIDES.items():
        p=side+'_'
        joint(p+'eye','head',np.array(pos[p+'eye'])+[0,-12,0])
        joint(p+'shoulder','upper_chest',p+'upper_arm')
        joint(p+'upper_arm',p+'shoulder',p+'lower_arm')
        joint('cap_roll_'+side,p+'shoulder',np.array(pos[p+'upper_arm'])+[85*s,0,0],pos[p+'upper_arm'])
        joint(p+'lower_arm',p+'upper_arm',p+'hand')
        joint('elbow_roll_'+side,p+'upper_arm',np.array(pos[p+'lower_arm'])+[65*s,0,0],pos[p+'lower_arm'])
        joint(p+'hand',p+'lower_arm',p+'middle_01')
        for name in DIGITS:
            last=p+'hand'
            for i,role in enumerate(('proximal','intermediate','distal'),1):
                key=p+name+'_'+str(i).zfill(2)
                joint(key,last,key[:-1]+str(i+1) if i<3 else fingertips[key],role=p+name+'_'+role)
                last=key
        joint(p+'upper_leg','hips',p+'lower_leg')
        joint('hip_roll_'+side,'hips',p+'lower_leg',pos[p+'upper_leg'])
        joint(p+'lower_leg',p+'upper_leg',p+'foot')
        joint('knee_roll_'+side,p+'upper_leg',np.array(pos[p+'lower_leg'])+[0,0,-82],pos[p+'lower_leg'])
        joint(p+'foot',p+'lower_leg',p+'toes')
        joint(p+'toes',p+'foot',(s*211,-221,39))
    for name,parent,origin,tip in bends():
        joint(name,parent,tip,origin)
    for name,parent,origin,tip in gear():
        joint(name,parent,tip,origin)
    return table

def axis_field(v,garment=False,belt=False):
    """Blend at the waist seam, lower ribs and clavicles. Never borrow the arms for the carrier."""
    x,y,z=v.T
    radius=np.abs(x)
    belt_mix=.55+.45*ease((z-1100)/118)
    pelvis=np.where(z>=1100.,1.-belt_mix,.45+.55*ease((1100.-z)/96))
    if belt:
        # The leather courses move together above the hips. Leave a
        # little flex between them. The cast links stay almost rigid.
        pelvis=.44-.18*ease((z-1078)/90.)
    ribs=ease((z-1162.)/213.)
    upper=ease((z-1300.)/160.)
    # Give the expanded neck seam the same owner as the head. Preserve
    # the shoulder contribution beyond the outside of the trapezius.
    low=81.+25.*ease((z-1543.)/57.)
    throat=ease((z-1492.)/108.)*(1.-ease((radius-low)/(154.-low)))
    if garment:
        # Let the collar follow the neck. Past its binding the strap is
        # anchored to the yoke. Twisting the whole pad turns the studs
        # inside out. Stiffening the collar as well cuts into a crouch.
        throat*=.88-.26*ease((radius-72.)/34.)
    yoke=ease((radius-56.)/150.)*ease((z-1350.)/157.)
    w={'hips':pelvis*(1-ribs),'spine':(1-pelvis)*(1-ribs),'chest':ribs*(1-upper),
       'upper_chest':ribs*upper*(1.-throat)*(1-yoke),'neck':ribs*upper*throat}
    for side,s in SIDES.items():
        w[side+'_shoulder']=ribs*upper*(1.-throat)*yoke*(s*x>0)
    return w

def body_field(v):
    w=axis_field(v)
    x,y,z=v.T
    a=abs(x)
    # Feather the cap into the shoulder, with a longer transition
    # through the medial wall. Keep every forearm vertex off the chest.
    under=ease((1494.-z)/103.)
    arm=ease((a-(124.+56.*under))/(221.-43.*under))*ease((z-1285.)/78.)
    for key in w:w[key]*=1.-arm
    # A deltoid crosses the pivot. Place some of the middle of the
    # muscle on a halfway frame to recover its volume when the arm drops.
    cap=ease((a-177.)/92.)*ease((z-1432.)/83.)*.93
    part=2.*arm*(1.-arm)*cap
    for key in w:w[key]*=(1.-arm*cap)
    # The outer arc needs more excursion than the cubital fold. Transfer
    # some pressure to the half-angle joint and finish before the bracer.
    back=ease((y+62.)/85.)
    delay=ease((550.-a)/71.)
    radius=98.+delay*(28.*back-8.)
    span=ease(.5+.5*(a-461.)/radius)
    helper=(.88-.19*delay)*g(a,461.,55.+delay*18.)*(.30+.70*back)
    for side,s in SIDES.items():
        w['cap_roll_'+side]=(s*x>0)*part
        portion=(s*x>0)*arm*(1.-(1.-arm)*cap)
        w[side+'_upper_arm']=portion*(1.-span)*(1.-helper)
        w[side+'_lower_arm']=portion*span*(1.-helper)
        w['elbow_roll_'+side]=portion*helper
    return w

def compact(field):
    labels=list(field)
    w=np.column_stack([field[k] for k in labels])
    if w.min() < -1.e-9 or np.max(abs(w.sum(axis=1)-1.))>1.e-6:
        raise ValueError('The skin field does not partition unity')
    w[w<1e-9]=0.
    if w.shape[1]>4:
        use=(w>0).sum(axis=1)>4
        if np.any(use):
            rows=np.flatnonzero(use)
            ids=np.argsort(-w[use],axis=1,kind='stable')[:,4:]
            w[rows[:,None],ids]=0.
    w=w/w.sum(axis=1)[:,None]
    return {k:w[:,i] for i,k in enumerate(labels) if w[:,i].max()>0}

def fields(parts):
    leg_weights(parts)
    for q in parts:
        if q.material in ('iris','sclera','pupil') and q.key.startswith('face_'):
            q.bind=q.key.split('_')[1]+'_eye'
        if q.bind:
            q.weights={q.bind:np.ones(len(q.vertices))}
        elif q.key=='torso_upper':
            q.weights=compact(body_field(q.vertices))
        elif q.key.startswith(('vest_','harness_','belt_')):
            q.weights=compact(loose_field(q,axis_field(q.vertices,True,q.key.startswith('belt_'))))
        if q.weights is None: raise ValueError('Missing weights on '+q.key)
        if min(c.min() for c in q.weights.values()) < 0: q.weights=compact(q.weights)

def slot(q):
    if q.key.startswith(('vest_','belt_','harness_')): return 'field_vest'
    if q.key.startswith('mask_'): return 'respirator'
    if q.key.startswith('bracer_'): return 'wrist_guard'
    if q.group in ('boots','boot_hardware','laces','tread'): return 'work_boots'
    if q.group in ('pockets','trousers','belt_loops','knee_pads'): return 'cargo'
    return None

def owner(q):
    if q.bind: return q.bind
    if q.key=='face_skin': return 'head'
    if q.key.startswith('hand_'): return q.key.split('_')[1]+'_hand'
    if q.key.startswith('belt_'): return 'spine'
    if q.key.startswith(('vest_','harness_')): return 'upper_chest'
    return 'motion'

def register(a,parts,atlas=True):
    bones=skeleton()
    refs={}
    for b in bones.values():
        refs[b.name]=a.bone(b.name,on=refs.get(b.parent),at=b.at*.001,toward=b.toward,
                         length=np.linalg.norm(b.tip-b.origin)*.001,role=b.role)
    fields(parts)
    bend_weights(parts)
    import reduction
    parts=reduction.apply(parts)
    if atlas:
        import atlas_apply
        parts=atlas_apply.prepare(a,parts,bones,profile='mobile')
    mounts={}
    slots={}
    for q in parts:
        b=bones[owner(q)]
        # Local geometry in the actual owning bone frame also gives a socket
        # on the part its natural moving parent after export.
        xyz=(q.vertices-b.origin)@b.axes*.001
        n=q.normals @ b.axes if q.normals is not None else None
        try:
            shape=mesh(xyz,q.faces,normals=n,uv0=q.uv,colors=q.colors,
                       weights=q.weights,weight_bits=16,two_sided=q.two_sided)
            ref=a.part(shape,on=refs[b.name],key=q.key,group=q.group,material=q.material)
        except Exception as ex:
            raise ValueError(f'Rigged part {q.key}. {ex}') from ex
        mounts.setdefault(b.name,ref)
        label=slot(q)
        if label: slots.setdefault(label,set()).add(q.group)
    for label,groups in slots.items():
        a.slot(label,groups=sorted(groups))
    for label,(bone,point) in SOCKETS.items():
        if label=='buckle': bone='spine'
        if bone in mounts:
            b=bones[bone]
            a.attach(label,on=mounts[bone],at=((point-b.origin)@b.axes)*.001,
                     facing=[0,-1,0]@b.axes,up=[0,0,1]@b.axes)
    return bones
