"""Performance controls for the complete assembly.

World-aligned axes at each joint in the rest pose. Successive deltas
are carried by their parent. Positions in mm, angles in degrees.
"""
import numpy as np
from scipy.spatial.transform import Rotation
from frame import SIDES
from figure_rig import skeleton
from greenware.motion import Skeleton, deform
from hands import curl,bend_turns

def rot(axis, degrees):
    return Rotation.from_euler(axis,degrees,degrees=True).as_matrix()

def controls(name):
    q={}
    loc={}
    def spine(x=0,z=0,tilt=0,look=0,nod=0):
        for joint,p in zip(('spine','chest','upper_chest'),(.44,.34,.22)):
            q[joint]=rot('xyz',(-x*p,tilt*p,z*p))
        for joint,p in (('neck',.52),('head',.48)):
            q[joint]=rot('xz',(nod*p,look*p))
    def legs(side,thigh=0,knee=0,foot=0,toes=0):
        for label,angle in zip(('upper_leg','lower_leg','foot','toes'),(thigh,knee,foot,toes)):
            q[side+'_'+label]=rot('x',angle)
        q['knee_roll_'+side]=rot('x',knee*.5)
        q['hip_roll_'+side]=rot('x',thigh*.5)
    def arm(side,fall=67.7,swing=8.,flex=23,out=19.2,close=.32,wrist=2.,shrug=3.):
        s=SIDES[side]
        q[side+'_shoulder']=rot('y',shrug*s)
        q[side+'_upper_arm']=rot('y',-shrug*s)@rot('x',swing)@rot('y',s*fall)
        q[side+'_lower_arm']=rot('y',s*out)@rot('z',-s*flex)
        q['elbow_roll_'+side]=rot('y',s*out/2)@rot('z',-s*flex/2)
        q[side+'_hand']=rot('z',s*wrist)
        for key,value in curl(close,side).items():
            q[key]=Rotation.from_quat(value).as_matrix()
    if name=='bind': return q,loc
    for side,s in SIDES.items():
        arm(side)
    if name=='stand':
        spine(nod=1.8)
        q['left_eye']=q['right_eye']=rot('x',-2.0)
    elif name=='turn':
        spine(-3,22,-4,39,6)
        arm('left',60,18,48,14,.66,8,1)
        arm('right',61,-12,15,14,.56,3,-2)
    elif name=='roll':
        arm('left',56,16,36,16,.06,6,-9)
        arm('right',49,-19,58,11,.3,0,-7)
        spine(-3,-14,3,21,-8)
    elif name=='reach':
        arm('left',-51,-24,24,-1,.05,1,-16)
        arm('right',-25,-24,69,-7,.4,7,-13)
        spine(3,6,4,-11,-17)
    elif name=='fist':
        for side in SIDES: arm(side,55,-17,87,4,1,-5)
    elif name=='sit':
        for side in SIDES:
            legs(side,-90,90)
            arm(side,61,-9,57,20,.24,-9)
        spine(-6,0,0,7,4)
    elif name=='crouch':
        for side in SIDES:
            legs(side,-62,104,-42)
            arm(side,54,4,30,6,.2,4,-4)
        spine(-35,0,0,0,-24)
    elif name=='walk':
        legs('left',-28,37,-9)
        legs('right',17,12,-5,-24)
        spine(-6,-9,1,6,-1)
        arm('left',64,22,19,13,.35,3)
        arm('right',66,-16,32,10,.4,0)
    elif name=='run':
        legs('left',-69,77,-13,2)
        legs('right',17,93,12,-12)
        spine(-21,-14,1,9,-13)
        arm('left',60,60,71,13,.67,-3)
        arm('right',60,-17,94,10,.8,0)
    else:
        raise ValueError(name)
    for side in SIDES:
        main=q.get(side+'_upper_arm')
        if main is not None:
            q['cap_roll_'+side]=Rotation.from_rotvec(.5*Rotation.from_matrix(main).as_rotvec()).as_matrix()
    q.update(bend_turns(q))
    return q,loc

def solve(q,loc=None,bones=None):
    """World deformation matrices in metres, usable on the exported bind skin."""
    if bones is None:bones=skeleton()
    rig=rig_for(bones)
    pose=rig.pose(q,{k:np.asarray(x)*.001 for k,x in (loc or {}).items()})
    return dict(zip(rig.names,pose))


def rig_for(bones):
    return Skeleton(tuple(bones),tuple(b.parent for b in bones.values()),
                    np.array([b.origin for b in bones.values()])*.001)


def skin(a,world):
    stack=np.stack([world[b.name] for b in a.bones])
    for p in a.parts:
        yield deform(p.positions,p.joints,p.weights,stack)
