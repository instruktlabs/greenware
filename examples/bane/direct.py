"""The performance score, in the shared unrotated bind frame.

sample returns joint rotation matrices and displacements in millimetres,
as in performance.controls. tracks converts that same performance to xyzw
and metres for Asset.clip. The web locomotion cycles stay in place.
The presentation take carries its own floor travel on the motion root.
"""
from __future__ import annotations
import numpy as np
from scipy.interpolate import PchipInterpolator
from scipy.spatial.transform import Rotation

from greenware.motion import two_bone, swing
from figure_rig import skeleton
from frame import SIDES
from hands import curl

DURATIONS = dict(Stand=4., Walk=1.25, Run=.75, Guard=3., Challenge=5.,
                 Jump=1.75, Strike=1.5, Slam=2.5, Crouch=2.75, Reel=20.)
LOOPS = ('Stand', 'Walk', 'Run', 'Guard', 'Challenge')
SPEEDS = dict.fromkeys(DURATIONS, 0.)
SPEEDS.update(Walk=.968, Run=2.72)
_B = skeleton()
_P = {k:b.origin for k,b in _B.items()}
_E = np.eye(3)
_GEAR = {}
_RAD = np.pi/180.


def _x(d):
    a=d*_RAD
    c,s=np.cos(a),np.sin(a)
    return np.array([[1.,0.,0.],[0.,c,-s],[0.,s,c]])


def _y(d):
    a=d*_RAD
    c,s=np.cos(a),np.sin(a)
    return np.array([[c,0.,s],[0.,1.,0.],[-s,0.,c]])


def _z(d):
    a=d*_RAD
    c,s=np.cos(a),np.sin(a)
    return np.array([[c,-s,0.],[s,c,0.],[0.,0.,1.]])


def _half(r):
    return Rotation.from_rotvec(.5*Rotation.from_matrix(r).as_rotvec()).as_matrix()


def _ease(a,b,x):
    v=max(0.,min(1.,(x-a)/(b-a)))
    return v*v*(3.-2.*v)


def _mix(a,b,t):
    return a+(b-a)*t


def _curve(rows,cycle=False):
    t,d=zip(*rows)
    if cycle:
        d=(d[-2],*d,d[1])
        t=(t[-2]-t[-1],*t,t[-1]+t[1])
    return PchipInterpolator(t,d,axis=0)


# Each row is distance behind the toe joint, height, and toe influence.
# These are the eleven active support points of the fitted lugged sole.
# The two sides mirror. The heel and toe rotate about the shoe's own width.
_SUPPORT=np.array([
    [228.443652,0,0],[-4.482931,.000923,.570397],[-6.040787,.007124,.601541],
    [-13.231571,.089467,.738903],[-15.525598,.111636,.779309],[-22.225802,.41066,.883055],
    [-24.274237,.68455,.909545],[-33.268468,1.633028,.988251],[-39.692101,2.855295,1.],
    [-50.734767,5.695054,1.],[-67.036924,10.330758,1.]])
_SHOE=np.degrees(np.arctan2(22.,157.))


def _rocking_table():
    # Match local contact velocity, including while the pressure centre
    # switches between the sole's ball and stiff tip. Integrate per degree.
    d=np.linspace(-40.,78.,4721)
    bend=np.minimum(np.maximum(0.,d)*.87,24.)
    y,h,w=_SUPPORT.T
    h=h-55.
    f=(d*_RAD)[:,None]
    b=((d-bend)*_RAD)[:,None]
    s=np.sin(f)*(1-w)+np.sin(b)*w
    c=np.cos(f)*(1-w)+np.cos(b)*w
    z=y*s+h*c
    a=y*c-h*s
    k=z.argmin(1)
    j=np.arange(len(k)-1)
    travel=np.r_[0.,np.cumsum(.5*((a[j,k[:-1]]-a[j+1,k[:-1]])+
                                  (a[j,k[1:]]-a[j+1,k[1:]])))]
    return d,travel-travel[1600],-z.min(1)-55.


_LUG=_rocking_table()


def _boot(side,track):
    """Track holds standing width, forward travel, clearance, pitch, and shoe yaw."""
    width,advance,height,pitch,yaw=track
    s=SIDES[side]
    heel=_P[side+'_foot']
    ball=_P[side+'_toes']
    basis=_z(s*_SHOE)
    heading=_z(s*yaw)
    roll=basis@_x(pitch)@basis.T
    toe=basis@_x(-min(max(pitch,0.)*.87,24.))@basis.T
    span,y,z=_LUG
    carry=basis @ np.array([0.,np.interp(pitch,span,y),np.interp(pitch,span,z)])
    relative=carry+(roll-_E)@(heel-ball)
    ankle=np.array([s*width,-advance,heel[2]+height])+heading@relative
    return ankle,heading@roll,toe


# One stride starts at heel contact. Entries are the fraction of stride travelled
# by the sole, the clearance of its lowest point and the pitch in degrees.
_GAIT={
    'Walk':_curve([
        (0.,(0,0,-12)),(.042,(0,0,-8)),(.108,(0,0,0)),(.31,(0,0,0)),
        (.39,(0,0,2)),(.46,(0,0,10)),(.5,(0,0,17)),(.56,(0,0,26)),
        (.60,(0,0,35)),(.66,(.034,24,43)),(.735,(.209,52,33)),
        (.81,(.51,37,12)),(.885,(.797,29,-6)),(.95,(.975,21,-13)),
        (1.,(1,0,-12))]),
    'Run':_curve([
        (0.,(0,0,-4)),(.049,(0,0,0)),(.164,(0,0,0)),(.240,(0,0,8)),
        (.295,(0,0,24)),(.355,(0,0,46)),(.41,(.008,57,57)),
        (.50,(.052,151,60)),(.578,(.137,197,55)),(.662,(.304,198,45)),
        (.75,(.575,125,20)),(.826,(.814,68,2)),(.92,(.978,30,-9)),
        (1.,(1,0,-4))])
}
_FIRST=_curve([(0.,(0.,0.,0.)),(.16,(0.,0.,8.)),(.29,(.04,12,22)),
              (.45,(.23,39,23)),(.67,(.67,31,3)),(.89,(.973,21,-11)),(1.,(1.,0.,-12.))])
_END=_curve([(.5,(0.,0.,17)),(.56,(0.,0.,26)),(.6,(0.,0.,35)),
            (.69,(.11,32,29)),(.79,(.458,38,12)),(.92,(.957,19,-6)),(1.,(1.,0.,0.))])


def _tread(action,u):
    walk=action=='Walk'
    stride=1000.*SPEEDS[action]*DURATIONS[action]
    progress,clearance,pitch=_GAIT[action](u)
    lift=np.sin(np.pi*progress)
    width=(119. if walk else 93.)+12.*lift
    return width,stride*((.265 if walk else .14)-u+progress),clearance,pitch,(-4. if walk else -6.)+3*lift


def travel(t):
    """Presentation travel in metres along -Y, excluding weight shifts."""
    u=(t-2.25)/.625
    if u<=0:return 0.
    if u>=9:return 4.84
    if u<1:return .605*(u**3-.5*u**4)
    if u<=8:return .605*(u-.5)
    v=9.-u
    return 4.84-.605*(v**3-.5*v**4)


def _reel_foot(t,side):
    # Contact 0 is the right foot. The left foot begins in front.
    # In world space the feet stay fixed throughout every support interval.
    def footprint(i):
        if i<0:return np.array([135.,38.15,2.])
        if i==7:return np.array([160.,4858.15,1.])
        if i>=8:return np.array([167.,4700.,5.])
        return np.array([119.,623.15+605.*i,-4.])
    side0=0 if side=='right' else -1
    phase=(t-2.875)/.625
    if phase<0 and side0==0:
        a,b=np.array([134.,-153.,8.]),footprint(0)
        progress,h,theta=_FIRST(max(0.,phase+1))
    elif phase>=7 and side0==-1:
        a=b=footprint(7)
        progress,h,theta=_GAIT['Walk'](min(.20,(phase-7)*.5))
    elif phase>=8:
        a=b=footprint(8)
        progress=h=theta=0.
    else:
        phase=max(-1.,phase)
        i=side0+2*int(np.floor((phase-side0)*.5))
        u=(phase-i)*.5
        a,b=footprint(i),footprint(i+2)
        progress,h,theta=(_END if i==6 and u>.5 else _GAIT['Walk'])(u)
        if i<0 and u<.28:theta=0.
    x,y,yaw=_mix(a,b,progress)
    lift=np.sin(np.pi*progress)
    return x+12.*lift,y,h,theta,yaw+3.*lift

# Arm controls in order from the shoulder down. Twist is distributed
# across the humerus, forearm and wrist to avoid a single corkscrew joint.
def _arm(fall=67.7,swing=8.,flex=23.,out=19.2,grip=.32,wrist=2.,shrug=3.,
         twist=0.,aim=0.,supinate=0.,bend=0.,roll=0.,protract=0.):
    return np.array([fall,swing,flex,out,grip,wrist,shrug,twist,aim,supinate,bend,roll,protract])


_LEFT=_arm(67.2,9.,24.,18.4,.31,2.,3.,-2.,0.,-3.)
_RIGHT=_arm(68.,6.,21.,18.6,.36,1.,3.,1.,0.,-4.)
_OPEN_L=_arm(8.7,.8,24.,-6.,.053,-2.,5.,-26.,-3.,-54.,-2.,-9.)
_OPEN_R=_arm(12.2,.55,25.,-5.,.077,-1.,5.,-26.,-2.,-52.,-4.,-10.)
_GUARD_L=_arm(66.,-41.,100.,10.,.95,-4.,-3.,14.,14.,-9.,3.,-6.,3.)
_GUARD_R=_arm(68.,-36.,103.,9.,.98,-5.,-3.,11.,11.,-8.,4.,-7.,2.)
_LOW_L=_arm(55.,-15.,43.,9.,.23,5.,-5.,-6.,9.,-9.)
_LOW_R=_arm(53.,-13.,47.,11.,.31,3.,-7.,-8.,8.,-10.)
_COIL_L=_arm(54.,4.,54.,16.,.59,2.,-6.,2.,13.,-8.,1.,0.,6.)
_COIL_R=_arm(43.,26.,81.,12.,.96,-2.,-7.,-6.,0.,-2.,2.,0.,-7.)
_CROSS=_arm(-3.,-24.,23.,6.,.985,-2.,-4.,-8.,60.,6.,0.,7.,4.)
_SLASH=_arm(18.,-26.,34.,11.,.50,-1.,-6.,-14.,43.,7.,0.,8.,4.)
_WIND_L=_arm(-54.,-16.,38.,0.,.93,-1.,-13.,-12.,25.,-13.,1.,-5.,2.)
_WIND_R=_arm(-48.,-14.,42.,4.,.94,-2.,-14.,-12.,28.,-9.,0.,-3.,2.)
_DRIVE_L=_arm(46.,-25.,31.,8.,.96,1.,-1.,4.,38.,1.,0.,-4.,3.)
_DRIVE_R=_arm(41.,-30.,24.,11.,.97,-1.,-1.,6.,41.,1.,2.,-3.,3.)


def _pose(root=(0.,0.,-3.,0.,0.),body=(0.,0.,0.),head=(0.,1.8,0.),
          eyes=(0.,-2.),l=_LEFT,r=_RIGHT):
    # Pelvis x,y,z, yaw, lateral tilt. Torso lean, world heading, tilt.
    # Relative head yaw, pitch, tilt. Eye yaw and pitch.
    return np.concatenate((root,body,head,eyes,l,r)).astype(float)


_STAND=_pose()
_OPEN=_pose((-10.,31.,-8.,-5.,-1.),(-3.,-2.,1.),(4.,-1.,.3),(-1.,1.),_OPEN_L,_OPEN_R)
_GUARD=_pose((-8.,-19.,-27.,-8.,2.),(10.,-12.,-3.),(13.,-3.,1.),(1.,-2.),_GUARD_L,_GUARD_R)
_SINK=_pose((17.,116.,-253.,-4.,-1.),(33.,8.,4.),(-8.,-24.,-2.),(1.,-4.),_LOW_L,_LOW_R)
_COIL=_pose((-34.,48.,-70.,-10.,-4.),(7.,-24.,6.),(25.,-3.,-4.),(4.,-4.),_COIL_L,_COIL_R)
_HIT=_pose((43.,-88.,-41.,11.,3.),(9.,26.,-5.),(-23.,-6.,5.),(-2.,-3.),_GUARD_L,_CROSS)
_OVERSHOOT=_pose((36.,-54.,-52.,10.,3.),(13.,27.,-4.),(-22.,-8.,5.),(-5.,-4.),_GUARD_L,
                 _arm(14.,-30.,32.,7.,.96,1.,-5.,-9.,47.,0.,3.,4.,4.))
_WIND=_pose((-13.,36.,-14.,-3.,-1.),(-6.,-9.,1.),(9.,3.,-1.),(3.,4.),_WIND_L,_WIND_R)
_SLAM=_pose((18.,72.,-252.,5.,2.),(38.,10.,-4.),(-8.,-13.,2.),(-3.,4.),_DRIVE_L,_DRIVE_R)
_RECOVER=_pose((12.,106.,-213.,2.,2.),(30.,14.,-3.),(-14.,-19.,1.),(-4.,-5.),_LOW_L,_LOW_R)


def _pose_curve(data,cycle=False):
    return _curve(data,cycle)


_STRIKE=_pose_curve([(0.,_STAND),(.25,_GUARD),(.48,_COIL),(.67,_HIT),
                     (.734,_OVERSHOOT),(1.01,_GUARD),(1.43,_STAND),(1.5,_STAND)])
_SLAM_ACTION=_pose_curve([(0.,_STAND),(.27,_COIL),(.86,_WIND),(1.02,_WIND),
                         (1.39,_SLAM),(1.55,_RECOVER),(1.79,.8*_RECOVER+.2*_STAND),
                         (2.35,_STAND),(2.5,_STAND)])
_CROUCH=_pose_curve([(0.,_STAND),(.18,_pose((8,18,-16,1,0),(4.,1.,0.),(5.,1.,0.))),
                     (.79,_SINK),(.99,_RECOVER*.14+_SINK*.86),
                     (1.53,_pose((-21,97,-240,-5,1),(30.,-11.,2.),(-20.,-20.,-1.),
                         (-4.,-4.),_LOW_L,_LOW_R)),
                     (1.82,_SINK),(2.44,_pose((4,3,-10,0,0),(3.,0.,1.),(1.,0.,-1.))),
                     (2.7,_STAND),(2.75,_STAND)])
_JUMP_UP=_pose((1.,-2.,21.,-3.,1.),(6.,0.,1.),(5.,-10.,-1.),(0.,0.),
                _arm(22.,-24.,36.,-3.,.54,0.,-13.,-17.,14.,-8.),
                _arm(36.,-29.,45.,0.,.61,0.,-10.,-17.,15.,-9.))
_JUMP_BACK=_pose((0.,72.,-174.,-1.,-2.),(28.,3.,-2.),(-3.,-18.,1.),(0.,-2.),
                  _arm(56.,11.,15.,7.,.37,-1.,0.,-6.),
                  _arm(54.,14.,18.,7.,.36,-1.,0.,-7.))
_JUMP=_pose_curve([(0.,_STAND),(.12,_pose((0.,10.,-15.,0.,0.),(5.,0.,0.))),
                   (.32,_JUMP_BACK),(.52,_JUMP_UP),(.76,_pose((1.,2.,21.,4.,1.),
                    (9.,6.,1.),(-4.,-4.,-1.),(0.,3.),
                    _arm(-12.,-26.,31.,-1.,.21,-3.,-14.,-12.,9.,-9.),
                    _arm(12.,-12.,28.,2.,.31,0.,-10.,-21.,5.,-15.))),
                   (1.,_pose((1.,8.,21.,3.,2.),(11.,5.,1.),(-5.,-3.,-1.),(0.,3.),
                              _LOW_L,_LOW_R)),(1.19,_SINK*.74+_STAND*.26),
                   (1.48,_pose((-5.,1.,-14.,0.,0.),(4.,2.,0.))), (1.71,_STAND),(1.75,_STAND)])
_CHALLENGE=_pose_curve([(0.,_OPEN),(1.1,_pose((-18.,17.,-13.,-6.,1.),(-1.,-6.,2.),
                    (-10.,3.,1.),(-4.,-3.),_OPEN_L,_OPEN_R)),
                   (2.32,_pose((12.,22.,-6.,-3.,1.),(-5.,6.,-2.),(17.,-4.,-3.),(4.,2.),
                    _arm(9.,-6.,32.,-3.,.13,-3.,-11.,-56.,4.,-31.,-2.,-5.),
                    _arm(13.,-4.,31.,-3.,.07,-2.,-8.,-59.,3.,-26.,1.,-4.))),
                   (3.25,_pose((14.,6.,-20.,-2.,0.),(1.,6.,-1.),(11.,5.,1.),(2.,-1.),
                    _arm(26.,0.,42.,2.,.39,0.,-2.,-44.,9.,-27.,1.,-10.),
                    _arm(24.,2.,40.,3.,.31,-1.,-4.,-41.,7.,-25.,0.,-11.))),
                   (4.41,_pose((-7.,29.,-7.,-4.,-1.),(-4.,-1.,1.),(2.,-2.,0.),
                    (1.,-2.),_OPEN_L,_OPEN_R)),(5.,_OPEN)],True)

# A rear hold, then the right wrist leads the drop. Eyes move before
# the head and the shoulder line catches up after the gaze has stopped.
_REEL_KEYS=_pose_curve([
    (0.,_OPEN),
    (.74,_pose((-15.,27.,-6.,-5.,-1.),(-4.,-3.,1.),(3.,-2.,1.),(-1.,2.),_OPEN_L,_OPEN_R)),
    (1.46,_pose((-11.,29.,-8.,-6.,0.),(-3.,-4.,1.5),(6.,0.,0.),(3.,-2.),_OPEN_L,_OPEN_R)),
    (1.82,_pose((0.,23.,-13.,-4.,0.),(0.,-.5,1.),(14.,2.,-2.),(4.,-2.),
                _arm(15.,1.,31.,1.,.14,-3.,-5.,-55.,2.,-26.,1.,-8.),
                _arm(23.,4.,33.,6.,.26,1.,-4.,-46.,2.,-21.,1.,-8.))),
    (2.22,_pose((37.,4.,-30.,-2.,-2.),(6.,6.,-2.),(11.,-3.,-1.),(0.,-2.),
                _arm(42.,7.,42.,13.,.39,-4.,1.,-21.,3.,-12.),
                _arm(53.,9.,36.,14.,.51,4.,1.,-12.,2.,-8.))),
    (2.67,_pose((16.,0.,-15.,4.,-2.),(6.,-2.,-1.),(5.,-2.,-1.),(-2.,-3.),
                _arm(62.,-5.,38.,18.,.47,1.,2.),_arm(65.,21.,13.,10.,.42,2.,2.))),
    (3.01,_STAND),(7.09,_STAND),
    (7.64,_pose((24.,23.,-19.,-4.,-2.),(8.,-3.,-2.),(8.,-4.,-1.),(1.,-3.),
                 _arm(64.,17.,21.,15.,.42),_arm(67.,-4.,27.,17.,.42))),
    (7.99,_pose((11.,24.,-23.,-4.,-1.),(5.,4.,-2.),(13.,-1.,-1.),(6.,-2.),
                 _arm(66.,4.,24.,20.,.34),_arm(66.,12.,24.,16.,.46))),
    (8.52,_pose((-6.,39.,-11.,-4.,0.),(2.,6.,-1.),(19.,-3.,-2.),(2.,-1.))),
    (9.14,_pose((-13.,41.,-11.,-4.,-1.),(1.,7.,1.),(17.,1.,-3.),(1.,-3.))),
    (9.63,_pose((-15.,35.,-13.,-3.,-1.),(3.,6.,1.),(10.,3.,-2.),(-6.,-3.))),
    (10.23,_pose((-9.,30.,-10.,-3.,-1.),(3.,1.,1.),(-11.,3.,3.),(-4.,-4.))),
    (10.71,_pose((0.,27.,-8.,-3.,0.),(2.,-4.,2.),(-18.,.5,3.),(-1.,-2.))),
    (11.38,_pose((3.,23.,-10.,-4.,0.),(2.,-5.,1.),(-16.,4.,2.),(1.,-4.))),
    (11.86,_pose((0.,16.,-16.,-4.,0.),(4.,-4.,1.),(-9.,6.,1.),(5.,-6.),
                 _arm(65.,11.,27.,17.,.49),_arm(66.,5.,29.,18.,.52))),
    (12.48,_pose((19.,18.,-21.,2.,2.),(2.,12.,-4.),(24.,0.,-3.),(4.,-3.),
                 _arm(61.,17.,39.,14.,.62),_arm(62.,-12.,21.,14.,.65))),
    (12.77,_pose((26.,21.,-25.,3.,2.),(3.,17.,-4.),(24.,-2.,-2.),(3.,-2.),
                 _arm(59.,20.,46.,13.,.69),_arm(62.,-13.,27.,14.,.73))),
    (13.51,_GUARD),(13.96,.82*_GUARD+.18*_COIL),
    (14.36,_COIL),(14.59,_HIT),(14.68,_OVERSHOOT),
    (15.06,_GUARD),(15.34,_pose((-11.,12.,-49.,-6.,-3.),(10.,-15.,-4.),(11.,-4.,1.),(0.,-3.),
                  _arm(39.,-5.,49.,17.,.56,4.,-8.,-8.,12.,-10.),_GUARD_R)),
    (15.59,_pose((-29.,-46.,-47.,-8.,-4.),(15.,-22.,4.),(21.,-8.,-5.),(2.,-4.),
                 _SLASH,_arm(52.,13.,81.,9.,.83,5.,-5.,-1.,0.,-5.))),
    (15.93,_GUARD),(16.29,.51*_COIL+.49*_WIND),(16.78,_WIND),
    (16.95,_WIND),(17.35,_SLAM),(17.56,_RECOVER),(18.05,_SINK),
    (18.38,_pose((-11.,103.,-201.,-6.,-2.),(27.,-4.,2.),(-9.,-24.,-2.),(-1.,-5.),_LOW_L,_LOW_R)),
    (19.15,_pose((-12.,27.,-6.,-4.,-1.),(-1.,-9.,2.),(-7.,-3.,-2.),(3.,0.),
                  _arm(59.,11.,31.,17.,.48,-3.,-3.),_arm(60.,9.,39.,18.,.44,1.,-2.))),
    (19.67,_pose((-4.,28.,-13.,-3.,0.),(3.,1.,1.),(0.,3.,0.),(-1.,-4.))),
    (20.,_pose((-4.,27.,-12.,-3.,0.),(2.,1.,1.),(1.,2.,0.),(-1.,-4.)))])


def _stride(action,phase):
    walk=action=='Walk'
    a=2.*np.pi*phase
    p=np.cos(a)
    shift=np.sin(a+.08)
    swing=np.cos(a-.12)
    if walk:
        def arm(s):
            return _arm(65.-.9*s*p,7.+17.*s*swing,24.-8.*s*np.cos(a-.43),
                        16.+1.8*s*p,.39-.035*s*np.sin(a),3.+3.*s*np.sin(a-.43),
                        2.+s*np.sin(a-.13),-3.-2*s*p,1.5-1.5*s*p,-6.)
        return _pose((33.*shift,2.*np.cos(a*2.),-31.-16.*np.cos(a*2.-.59),-5.2*p,-2.1*shift),
                    (6.5-.9*np.cos(2*a),5.6*swing,1.9*shift),
                    (-5.*np.cos(a+.04),-4.+.6*np.cos(2*a+.1),-.9*shift),
                    (-.7*p,-2.),arm(1),arm(-1))
    def arm(s):
        return _arm(62.-1.4*s*p,10.+37.*s*swing,77.-14.*s*np.cos(a-.33),
                    10.-3.5*s*p,.71-.06*s*np.sin(a),2.+4.*s*np.sin(a-.47),
                    1.-1.5*s*np.sin(a),-2.-4.*s*p,5.-2.*s*p,-7.)
    return _pose((19.*shift,-8.,-38.-50.*np.cos(a*2.-1.94),-7.*p,-2.6*shift),
                 (16.-2.7*np.cos(2*a-.7),8.8*swing,3.2*shift),(-8.*p,-13.,-2.*shift),
                 (0.,-3.),arm(1),arm(-1))


def _acting(action,t):
    """Return the torso, arm drives and two planted or airborne shoes."""
    a=2.*np.pi*t/DURATIONS[action]
    h=0.
    if action in ('Walk','Run'):
        phase=t/DURATIONS[action]
        pose=_stride(action,phase)
        feet=[_tread(action,(phase+p)%1.) for p in (0.,.5)]
    elif action=='Reel':
        influence=_ease(2.31,2.96,t)*(1.-_ease(7.05,7.93,t))
        pose=_mix(_REEL_KEYS(t),_stride('Walk',(t-2.25)/1.25),influence)
        pose[1]-=travel(t)*1000.
        feet=[_reel_foot(t,side) for side in SIDES]
    else:
        if action=='Stand':
            pose=_STAND.copy()
            pose[:5]+=[5.*np.sin(a),1.7*np.sin(a),-1.3*(1.-np.cos(a)),.73*np.sin(a),.54*np.sin(a)]
            pose[6:13]+=[1.7*np.sin(a),-.45*np.sin(a),4.2*np.sin(a),.67*np.sin(a*2),
                        -.87*np.sin(a),2.*np.sin(a*2),-.5*np.sin(a)]
        elif action=='Guard':
            pose=_GUARD.copy()
            pose[:5]+=[19.*np.sin(a*2),7.*np.sin(a),-8.*np.sin(3.*a),3.*np.sin(2.*a),1.8*np.sin(a*2)]
            pose[5:13]+=[1.2*np.sin(3*a),5.*np.sin(a),2.*np.sin(2*a),-5.*np.sin(a),
                         -1.1*np.sin(3*a),-.9*np.sin(a),-2.*np.sin(a),.6*np.sin(3*a)]
            for i,s in enumerate((1,-1)):
                j=13+i*13
                pose[j:j+4]+=[s*1.5*np.sin(a),s*4.*np.sin(2*a),s*3.*np.sin(2*a+.36),s*2.*np.cos(2*a-.18)]
        else:
            pose={'Challenge':_CHALLENGE,'Crouch':_CROUCH,'Slam':_SLAM_ACTION,
                  'Strike':_STRIKE,'Jump':_JUMP}[action](t)
        feet=[(168.,41.,0.,0.,1.),(165.,-56.,0.,0.,2.)]
        if action=='Challenge':
            feet=[_reel_foot(0.,side) for side in SIDES]
        if action=='Guard':
            feet=[(165.,157.,0.,0.,-4.),(164.,-142.,0.,0.,9.)]
        if action=='Jump':
            flight=max(0.,min(1.,(t-.52)/.48))
            h=4905.*.48*.48*flight*(1.-flight)
            toe=20.*_ease(.438,.52,t)*(1.-_ease(1.,1.079,t))
            f=np.sin(flight*np.pi)**2
            pose[2]+=h
            feet=[(w+h*.012,y+f*dy,h+f*dz,toe+f*da,z)
                  for (w,y,_,_,z),dy,dz,da in zip(feet,(74.,-89.),(102.,83.),(3.,14.))]
    if action not in ('Walk','Run'):
        breath=np.sin(a*(6 if action=='Reel' else 1))
        pose[5]+=.67*breath
        pose[9]-=.48*breath
        for j in (13,26):
            pose[j+6]-=.77*breath
            pose[j+2]+=.60*breath
    return pose,feet

def _core(action,t):
    pose,tracks=_acting(action,t)
    feet={side:_boot(side,tr) for side,tr in zip(SIDES,tracks)}
    shift=pose[:3].copy()
    yaw,rock=pose[3:5]
    lean,turn,tilt=pose[5:8]
    q={'hips':_z(yaw)@_y(rock)}
    # The lower envelope is reach with a small amount of knee flexion.
    # Round the transition where one load-bearing leg takes over the other.
    for side,(ankle,_,_) in feet.items():
        hip,knee,heel=(_P[side+'_'+key] for key in ('upper_leg','lower_leg','foot'))
        lengths=np.linalg.norm(hip-knee)+np.linalg.norm(heel-knee)
        pivot=_P['hips']+q['hips']@(hip-_P['hips'])
        reach=np.sqrt(max(0.,(lengths-1.8)**2-np.sum((ankle-pivot-shift)[:2]**2)))
        highest=ankle[2]+reach-pivot[2]
        shift[2]=min(shift[2],highest)-max(0.,9.-abs(shift[2]-highest))**2/36.
    for joint,frac in zip(('spine','chest','upper_chest'),(.39,.36,.25)):
        q[joint]=_z(frac*(turn-yaw))@_x(frac*lean)@_y(frac*(tilt-rock))
    return pose,q,shift,feet


_GRIPS={}


def _digits(side,amount):
    # Interpolate adjacent samples of the continuous authored finger drive.
    # Cache in joint space, never in vertex space.
    u=amount*160.
    i=min(159,int(u))
    for j in (i,i+1):
        if (side,j) not in _GRIPS:
            q=curl(j/160.,side)
            _GRIPS[side,j]=(tuple(q),np.array(list(q.values())))
    names,low=_GRIPS[side,i]
    high=_GRIPS[side,i+1][1]
    return zip(names,Rotation.from_quat(_mix(low,high,u-i)).as_matrix())


def _limbs(q,shift,feet,pose):
    look,nod,cant,gaze,pitch=pose[8:13]
    for joint,w in [('neck',.52),('head',.48)]:
        q[joint]=_z(look*w)@_x(nod*w)@_y(cant*w)
    for i,(side,s) in enumerate(SIDES.items()):
        key=side+'_'
        q[key+'eye']=_z(gaze-.45*s)@_x(pitch)
        ankle,foot,toe=feet[side]
        hip,knee,heel=(_P[key+item] for item in ('upper_leg','lower_leg','foot'))
        parent=q['hips']
        local=_P['hips']+parent.T@(ankle-shift-_P['hips'])
        pole=hip+parent.T @ np.array([s*142.,-940.,-217.])
        reach=two_bone(hip,knee,heel,target=local,pole=pole)
        if reach.error_m>1.e-6:raise ValueError('Unreachable ankle')
        q[key+'upper_leg']=reach.upper
        q[key+'lower_leg']=reach.lower
        q['hip_roll_'+side]=_half(reach.upper)
        q['knee_roll_'+side]=_half(reach.lower)
        q[key+'foot']=(parent @ reach.upper @ reach.lower).T @ foot
        q[key+'toes']=toe

        j=13+i*13
        fall,sweep,flex,out,grip,wrist,shrug,twist,aim,supinate,bend,roll,protract=pose[j:j+13]
        clav=_z(-s*protract)@_y(s*shrug)
        upper=clav.T@_z(-s*aim)@_x(sweep)@_y(s*fall)@_x(twist)
        fore=_y(s*out)@_z(-s*flex)@_x(supinate)
        q[key+'shoulder']=clav
        q[key+'upper_arm']=upper
        q[key+'lower_arm']=fore
        q['cap_roll_'+side]=_half(upper)
        q['elbow_roll_'+side]=_half(fore)
        q[key+'hand']=_z(s*wrist)@_y(s*bend)@_x(roll)
        q.update(_digits(side,float(grip)))
        for digit in ('index','middle','ring','little'):
            q['bend_'+key+digit]=_half(q[key+digit+'_02'])


def _straps(action):
    """Drive the loose red tabs and webbing ends from their moving keepers."""
    duration=DURATIONS[action]
    count=int(duration*48)
    period=action in LOOPS
    lead=count if period else 24
    times=np.arange(-lead,count+3)/48.
    frames={'chest':[],'upper_chest':[]}
    for t in times:
        local=t%duration if period else max(0.,min(duration,t))
        _,q,shift,_=_core(action,local)
        m=np.eye(4)
        m[:3,3]=shift*.001
        for j in ('hips','spine','chest','upper_chest'):
            axis=m[:3,:3].copy()
            m[:3,3]+=axis@((_E-q[j])@_P[j])*.001
            m[:3,:3]=axis@q[j]
            if j in frames:frames[j].append(m.copy())
    hinges={}
    for i,(name,b) in enumerate(_B.items()):
        if not name.startswith(('tab_','ribbon_')):continue
        tab=name.startswith('tab_')
        data=swing(times,np.array(frames[b.parent]),pivot=b.origin*.001,tip=b.tip*.001,
                   axis=(1.,0.,0.),frequency=(3.72 if tab else 4.8)+.11*(i%2),
                   damping=.48 if tab else .40,
                   limits=(-6.,.5) if tab else (-9.,.5),gain=.91)
        # Compression is stopped by the underlying panel. Flex is visible
        # when the free end moves forward and out of the carrier.
        data=data[lead:lead+count+1]
        if period:
            data[-1]=data[0]
        else:
            data=data*np.clip(np.minimum(times[lead:lead+count+1],duration-times[lead:lead+count+1])/.12,0.,1.)
        hinges[name]=data
    return hinges


def sample(action,seconds):
    """Evaluate one time. Cycles repeat, other takes hold their end keys."""
    d=DURATIONS[action]
    t=float(seconds)
    if not np.isfinite(t):raise ValueError('Use finite seconds')
    t=t%d if action in LOOPS else max(0.,min(d,t))
    pose,q,shift,feet=_core(action,t)
    _limbs(q,shift,feet,pose)
    if action not in _GEAR:_GEAR[action]=_straps(action)
    i=min(int(t*48),int(d*48)-1)
    for key,angles in _GEAR[action].items():
        q[key]=_x(_mix(angles[i],angles[i+1],t*48-i))
    return q,{'motion':shift}


def _tread_samples(side):
    y,h,w=_SUPPORT.T
    points=np.vstack([np.column_stack((np.full(len(y),x),y,h-55.)) for x in (-64.,64.)])
    return points@_z(SIDES[side]*_SHOE).T,np.tile(w,2)[:,None]


_PATCH={side:_tread_samples(side) for side in SIDES}


def _contact_error(action,time,left,right):
    """Roll the weighted outsole with the halfway GLB interpolation.
    
    A constant-rate recording can drive a fast knee several millimetres
    below a planted foot. Add keys where the active boot would slip.
    """
    _,feet=_acting(action,time)
    u,sh0=left
    v,sh1=right
    shift=.5*(sh0['motion']+sh1['motion'])
    keys=('hips',)+tuple(s+'_'+k for s in SIDES for k in ('upper_leg','lower_leg','foot','toes'))
    a=Rotation.from_matrix(np.array([u[k] for k in keys])).as_quat()
    b=Rotation.from_matrix(np.array([v[k] for k in keys])).as_quat()
    half=Rotation.from_quat(a+np.where((a*b).sum(1,keepdims=True)<0.,-b,b)).as_matrix()
    maximum=0.
    for i,(side,goal) in enumerate(zip(SIDES,feet)):
        thigh,shin,heel,ball=(_P[side+'_'+k] for k in ('upper_leg','lower_leg','foot','toes'))
        hip=half[0]
        above=hip@half[1+4*i]
        below=above@half[2+4*i]
        foot=below@half[3+4*i]
        toe=half[4+4*i]
        ankle=_P['hips']+shift+hip@(thigh-_P['hips'])+above@(shin-thigh)+below@(heel-shin)
        points,w=_PATCH[side]
        def lugs(origin,sole,bend):
            return origin+(ball-heel+points+(points@(bend-_E).T)*w)@sole.T
        actual=lugs(ankle,foot,toe)
        zmin=float(actual[:,2].min())
        if goal[2]>.2:
            maximum=max(maximum,-zmin)
            continue
        expected=lugs(*_boot(side,goal))
        near=expected[:,2]-expected[:,2].min()<.2
        slip=np.max(abs(actual[near,:2]-expected[near,:2]))
        maximum=max(maximum,float(slip),abs(zmin-goal[2]))
    return maximum


def clock(action,fps=24):
    """Base frame times plus small subdivisions to protect ground contact."""
    steps=round(DURATIONS[action]*fps)
    if steps<1:raise ValueError('Provide a positive sampling rate')
    base=np.linspace(0.,DURATIONS[action],steps+1)
    # Always land exactly on a change of support. Otherwise a midpoint
    # could already be airborne while the first third is still planted.
    transitions={'Jump':(.52,1.),'Walk':(.125,.75),'Run':(.26625,.64125),'Reel':(2.35,)}
    if action in transitions:base=np.unique(np.r_[base,transitions[action]])
    values={float(t):sample(action,t) for t in base}
    pairs=list(zip(base[:-1],base[1:]))
    for _ in range(4):
        split=[]
        for lo,hi in pairs:
            mid=(lo+hi)*.5
            if _contact_error(action,mid,values[lo],values[hi])>.38:
                values[mid]=sample(action,mid)
                split.extend([(lo,mid),(mid,hi)])
        pairs=split
        if not pairs:break
    times=np.array(sorted(values))
    return times,[values[t] for t in times]


def tracks(action,fps=24):
    """Return one clock and named xyzw/xyz arrays in Greenware clip units."""
    times,values=clock(action,fps)
    rotations={}
    for key in _B:
        if key not in values[0][0]:continue
        m=np.array([q[key] for q,_ in values])
        if np.abs(m-_E).max()<1.e-9:continue
        r=Rotation.from_matrix(m).as_quat()
        if r[0,3]<0.:r[0]*=-1.
        sign=np.where((r[1:]*r[:-1]).sum(1)<0.,-1.,1.)
        r[1:]*=np.cumprod(sign)[:,None]
        rotations[key]=r
    return times,rotations,{'motion':np.array([p['motion'] for _,p in values])*.001}
