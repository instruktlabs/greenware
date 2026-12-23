"""Sewn boot pieces, facing, eyelets, lacing and the buckled instep strap."""
from __future__ import annotations

import numpy as np
from scipy.interpolate import CubicSpline

from legs_anatomy import bell, ramp
from legs_boot import PI, _DIMS, _stack, upper
from legs_tools import grid, leather, pipe, perimeter, rounded, unit


def _binding(p, path, r=.61, *, close=False, distant=False):
    if p.i in (3,4) and not distant:
        return
    p.add('boot_binding','boots','lace',pipe(path,r,p.n(5,4,6,4,4),close))


def _cut(p,key,base,norm,thick,under=.27,*,lined=False):
    front=base+np.asarray(thick)[...,None]*norm
    lining=base+np.asarray(under)[...,None]*norm
    fitted=key in ('boot_counter','boot_quarters','boot_facing')
    p.add(key,'boots','boot',leather(front,lining,lined=lined,fitted=fitted))
    return front


def _heel(p):
    """Counter, back strip, and turned reinforcement around the shaft."""
    x,v=grid(p.n(32,21,52,14,11),p.n(19,10,29,7,5))
    a=PI+x*(1.30+.066*v)
    top=116.-60*x*x+2.5*p.sign*x
    z=top+(29.4-top)*v
    base,norm=upper(a,z,p.sign)
    q=3.35+.91*np.sin(PI*v)+.45*bell(v,.08,.067)
    counter=_cut(p,'boot_counter',base,norm,q)
    path=np.vstack([counter[-2:0:-1,0],counter[0],counter[1:-1,-1]])
    _binding(p,path,.85,distant=True)
    inset=p.n(1,1,2,1,1)
    _binding(p,counter[inset,2:-2],.47)

    x,v=grid(p.n(8,5,12,4,3),p.n(31,18,50,10,6))
    z=249.-132.*v
    a=PI+x*(.165+.054*v**4)
    base,norm=upper(a,z,p.sign)
    q=2.9+.73*bell(abs(x),.83,.22)
    stay=_cut(p,'boot_stay',base,norm,q)
    low=z[:,0]<225.
    _binding(p,stay[low,0])
    _binding(p,stay[low,-1])

    x,v=grid(p.n(66,39,116,25,18),p.n(6,4,9,3,3))
    a=PI*x
    z=242.5+1.8*np.cos(a)-12.8*v
    base,norm=upper(a,z,p.sign)
    upper_rim=_cut(p,'boot_collar',base,norm,2.9+1.5*bell(v,.16,.19))
    _binding(p,upper_rim[-1,:-1],.73,close=True)


def _at_y(y,z):
    front,back,_=np.moveaxis(_DIMS(z),-1,0)
    return np.arccos(np.clip((front+back-2.*y)/(back-front),-.999,.999))


def _quarters(p):
    x,v=grid(p.n(29,15,45,9,6),p.n(22,12,35,8,5))
    for side in (1,-1):
        u=.5+.5*x*side
        top=92.+40.*u-3.4*bell(u,.18,.11)
        bottom=48.+15.*np.sin(PI*(u+.15))-10.5*u**3+4.*(1-u)**9
        z=top+(bottom-top)*v
        y=-132.+85.*u+(8.*v+7.*np.sin(PI*v))*(1.-u)
        a=_at_y(y,z)*side
        base,norm=upper(a,z,p.sign)
        q=3.3+.8*bell(v,.88,.12)+.7*bell(u,.4,.19)-1.05*(1.-u)**6
        panel=_cut(p,'boot_quarters',base,norm,q,.13)
        # A four-millimetre corner cut keeps the rolled thread round where
        # the heel-facing edge doubles back toward the counter.
        edge=panel[:,0 if side>0 else -1]
        bottom=panel[-1,::side]
        corner=edge[-1]
        first=edge[np.linalg.norm(edge-corner,axis=1)>4.8]
        last=bottom[np.linalg.norm(bottom-corner,axis=1)>4.8]
        t=np.linspace(0.,1.,p.n(7,5,10,4,3))[:,None]
        arc=(1.-t)**2*first[-1]+2.*t*(1.-t)*corner+t*t*last[0]
        path=np.vstack([first[:-1],arc,last[1:]])
        _binding(p,path,.94)
        inset=p.n(2,1,2,1,1)
        _binding(p,panel[-1-inset,inset:-inset],.44)


def _angle(z):
    return .568-.234*ramp(z,118.,92.)+.04*bell(z,131.,17.)


def _tongue(p):
    x,v=grid(p.n(19,12,31,8,6),p.n(48,26,77,15,10))
    z=242.-149.*v
    a=x*(_angle(z)-.037)
    base,norm=upper(a,z,p.sign)
    q=3.5+.7*np.cos(PI*x*.5)+1.1*bell(v,.05,.04)-1.36*v**19
    tongue=_cut(p,'boot_tongue',base,norm,q)
    _binding(p,np.vstack([tongue[:0:-1,0],tongue[0],tongue[1:,-1]]),.74)
    x,v=grid(p.n(11,7,16,5,5),p.n(51,26,85,16,16))
    for side in (1,-1):
        u=.5+.5*x*side
        z=239.5-148.2*v+1.2*u*v**6
        a=side*(_angle(z)-.167+u*(.562-.102*v+.021*np.cos(PI*v*3)))
        base,norm=upper(a,z,p.sign)
        q=5.75+.56*bell(u,.1,.12)+.95*bell(u,.90,.095)-2.23*v**31
        piece=_cut(p,'boot_facing',base,norm,q,1.37-1.29*v**14)
        _binding(p,np.vstack([piece[:-1,0],piece[-1],piece[-2::-1,-1]]),.66)


_LACE_H = np.array([96.4,106.2,118.6,135.,157.,181.,205.,227.])


def _eyelet(p,side,z):
    a=side*_angle(z)
    base,norm=upper(a,z,p.sign)
    centre=base+6.9*norm
    ex=unit(upper(a+.002,z,p.sign)[0]-upper(a-.002,z,p.sign)[0])
    ey=np.cross(norm,ex)
    n=p.n(15,10,22,8,6)
    arc=np.arange(n)*2.*PI/n
    ray=np.cos(arc)[:,None]*ex+np.sin(arc)[:,None]*ey
    p.add('boot_eyelets','boot_hardware','metal',
          pipe(centre+4.76*ray,.98,p.n(7,5,9,4,4),True,reference=norm))
    v=np.vstack([centre-.36*norm+3.98*ray,centre-.8*norm])
    f=np.stack([np.full(n,n),np.arange(n),np.roll(np.arange(n),-1)],axis=1)
    p.add('boot_grommets','boot_hardware','dark',(v,f))
    return centre


def _laces(p):
    """Lace sections rise out of a pair of eyelets and cross at two heights."""
    eyes={}
    for h in _LACE_H:
        for side in (-1,1):
            eyes[side]=_eyelet(p,side,h)

    seg=p.n(21,11,34,7,5)
    n=p.n(7,5,9,4,4)
    u=np.linspace(0,1,seg)
    if seg<10:
        u=np.r_[0.,.095,u[1:-1],.905,1.]

    def span(lo,hi,side,over):
        # The angle slows at both ends so the lace exits each ferrule on
        # a curve. The two strands in a common eyelet use opposite edges.
        along=ramp(u,0,1)
        z=lo+(hi-lo)*along
        a=side*_angle(z)*(1.-2.*along)
        base,norm=upper(a,z,p.sign)
        hump=ramp(u,0,.094)*ramp(u,1,.906)
        rest=ramp(u,.16,.39)*ramp(u,.84,.61)
        distance=7.1+hump*(3.26-1.54*rest+(3.84*bell(u,.5,.16) if over else 0.))
        path=base+norm*distance[:,None]
        # Give returning and outgoing strands separate halves of the eye.
        tangent=unit(upper(a+.002,z,p.sign)[0]-upper(a-.002,z,p.sign)[0])
        vertical=unit(np.cross(norm,tangent))
        low=1.88 if lo!=hi else -1.88
        skew=low*bell(u,0,.18)-1.88*bell(u,1,.18)
        path+=vertical*skew[:,None]
        # The braid compresses through the metal throat.
        diameter=1.02+.54*ramp(u,.05,.23)*ramp(u,.95,.77)
        p.add('boot_lace','laces','lace',pipe(path,diameter,n))

    span(_LACE_H[0],_LACE_H[0],1,False)
    for i,(lo,hi) in enumerate(zip(_LACE_H[:-1],_LACE_H[1:])):
        span(lo,hi,1,bool(i%2))
        span(lo,hi,-1,not i%2)
    _tie(p,eyes,n)


def _line(points,steps):
    """Centripetal interpolation through the turns in the loose braid."""
    path=np.array(points,float)
    t=np.r_[0.,np.cumsum(np.sqrt(np.linalg.norm(np.diff(path,axis=0),axis=1)))]
    return CubicSpline(t,path,bc_type='natural')(np.linspace(0.,t[-1],steps))


def _tie(p,eyes,n):
    """Two bights, two loose tails and a tight winding over the tongue."""
    centre=np.array([-3.1+1.25*p.sign,-75.,230.4])
    for side in (-1,1):
        bias=side*p.sign
        start=eyes[side]+[0.,-.12,1.85]
        entry=_line([start,start+[side*1.65,-2.38,.06],
                     start+[side*1.45,-6.09,-.23],centre+[side*20.,9.,-1.1],
                     centre+[side*10.,3.65,-.72],centre+[side*6.,1.84,-.16],
                     centre+[side*2.2,1.9,.12]],
                    p.n(18,11,26,9,7))
        extent=np.linspace(0.,1.,len(entry))
        radius=1.03+.54*ramp(extent,.065,.31)*ramp(extent,.93,.67)
        p.add('boot_lace','laces','lace',pipe(entry,radius,n,reference=[0.,0.,1.]))
        width=35.7+2.9*bias
        depth=30.4-3.6*bias
        bight=_line([[2.,-.36,1.95],[8.,-.93,2.04],[14.,-2.3,-.48],[26.,-1.6,-6.9],
                     [width,-1.45,-depth*.68],[width-1.35,-1.2,-depth],
                     [width-10.,-1.75,-depth+.81],[17.9,-2.1,-depth*.61],
                     [10.8,-1.92,-6.7],[7.,-.66,-2.04],[2.,-.36,-1.98]],p.n(33,21,51,15,13))
        radius=1.+.51*ramp(bight[:,0],5.,12.)
        p.add('boot_bow','laces','lace',
              pipe(centre+bight*[side,1.,1.],radius,n,reference=[0.,1.,0.],oval=.89))
        fall=47.+6.8*bias
        cord=_line([[1.83,-2.21,.08],[6.4,-2.8,.01],[9.9,-6.2,-3.1],[12.8,-8.,-14.1],
                    [13.1+1.7*bias,-8.6,-27.],[16.2+1.9*bias,-6.,-fall]],
                   p.n(18,11,27,8,8))
        radius=.97+.52*ramp(cord[:,0],6.1,11.4)
        cord=centre+cord*[side,1.,1.]
        p.add('boot_bow','laces','lace',pipe(cord,radius,n,reference=[0.,1.,0.]))
        tip=unit(cord[-1]-cord[-2])
        sleeve=cord[-1]+np.array([-.15,1.,8.4,8.9])[:,None]*tip
        p.add('boot_tips','laces','dark',
              pipe(sleeve,np.array([1.57,1.55,1.43,.18]),n,reference=[0.,1.,0.]))
    t=np.linspace(0.,1.,p.n(34,20,47,15,15))
    angle=2.*PI*(1.82*t+.14)
    around=centre+_stack((t-.5)*9.5,5.64*np.sin(angle),5.64*np.cos(angle))
    p.add('boot_knot','laces','lace',pipe(around,1.68,n,reference=[1.,0.,0.]))


def _instep(p):
    """A broad doubled band over the tongue, turning down into either quarter."""
    n=p.n(31,19,49,13,9)
    m=p.n(11,7,18,5,4)
    end=p.n(16,9,25,6,4)
    x,v=grid(n,m)
    w=1.-2.*v
    a=1.17*x
    h=134.-22.*np.abs(x)**1.55+(10.+2.*x*x)*w
    base,_=upper(a,h,p.sign)
    # Leather bridges the fine wrinkles underneath the band. Carry a
    # smooth direction across the width instead of following each dent.
    norm=unit(_stack(1.2*np.sin(a),-np.cos(a),.89-.68*x*x))
    offset=18.53-9.83*ramp(np.abs(x),.31,1.)+.49*np.cos(2.*PI*v)
    panel=base+norm*offset[...,None]
    under=base+norm*(offset-3.4)[...,None]
    # Hold the outer band over the buckle tongue and turn both ends in
    # over the shallow arch. A narrow lip along each edge breaks the roll.
    sections=[]
    for side in (-1,1):
        along=np.linspace(0.,1.,end+1)[1:][None,:]
        edge=0 if side<0 else -1
        width=w[:,0,None]
        y=(1.-along)*base[:,edge,1,None]+(21.+6.5*width-4.*width**6)*along
        z=(1.-along)*h[:,edge,None]+(68.+13.*width)*along
        a=side*_at_y(y,z)
        core,_=upper(a,z,p.sign)
        normal=unit(_stack(float(side),-.35+.49*along,.19-.11*along))
        q=8.7+.49*np.cos(PI*(1.-width))+.2*bell(along,.47,.22)-.1*along**5
        face=core+normal*q[...,None]
        inner=core+normal*(q-3.4)[...,None]
        sections.append((face[:,::side],inner[:,::side]))
    front=np.concatenate([sections[0][0],panel,sections[1][0]],axis=1)
    inner=np.concatenate([sections[0][1],under,sections[1][1]],axis=1)
    p.add('boot_strap','boots','boot',leather(front,inner,lined=True))
    _binding(p,front[0],.86)
    _binding(p,front[-1],.86)
    if p.i in (0,2):
        inset=1 if p.i==0 else 2
        _binding(p,front[inset],.36)
        _binding(p,front[-1-inset],.36)

    # Buckle frame and a separate bent prong, only on the outer side.
    centre=np.array([58.2,-26.,97.])
    along=unit(np.array([-.046, .843, -.538]))
    across=unit(np.array([-.05, .538, .843]))
    shape=rounded(28.,34.5,4.,p.n(6,4,9,3,2))
    frame=centre+shape[:,:1]*along+shape[:,1:]*across
    n=p.n(9,6,13,5,4)
    p.add('boot_buckle','boot_hardware','metal',pipe(frame,1.87,n,True))
    t=np.linspace(-14.1,14.,p.n(9,6,14,4,3))[:,None]
    pin=centre+t*along+np.array([1.,0.,0.])*(.5+1.75*np.cos(t*.183))
    p.add('boot_pin','boot_hardware','metal',pipe(pin,1.43,n))
    t=np.linspace(-13.,13.,p.n(7,5,10,4,3))[:,None]
    bar=centre-9.8*along+t*across
    p.add('boot_bar','boot_hardware','metal',pipe(bar,1.65,n))
    # The strap tail returns under a narrow transverse leather keeper.
    x,v=grid(p.n(6,4,10,3,3),p.n(11,7,18,5,4))
    along_end=centre+(22.+4.6*x)[...,None]*along+(15.6-31.2*v)[...,None]*across
    along_end[...,0]=58.9-3.4*(2.*v-1)**6
    p.add('boot_keeper','boots','boot',leather(along_end,along_end-[2.8,0.,0.],lined=True))


def details(p):
    _heel(p)
    _quarters(p)
    _tongue(p)
    _laces(p)
    _instep(p)
