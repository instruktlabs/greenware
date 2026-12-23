"""Load paths on the padded carrier. Cut straps, sewn returns and bridle hardware.

The breast straps bridge the dip below the pectorals. Their ends are stitched
back onto the carrying loop. Only the outer tails hang free.
"""
import numpy as np
from scipy.interpolate import CubicSpline, PchipInterpolator
from vest_tools import Cloth, xyz, lift, unit, dot, profile, ellipse, sweep, cut_frame, PI, g, ease, curve, pathlen
from vest_cast import path_frame, mount, place, press, hem, stitch, slider
from vest import face, drape, saddle

class Bench:
    def __init__(self,detail):
        self.detail=detail
        self.bins={}
        for name,group,mat in [
            ('breast','harness','webbing'),('yoke','shoulder_tapes','webbing'),
            ('lining','shoulder_pads','vest'),('spine','back_tape','webbing'),
            ('bridges','joining_tabs','webbing'),('tails','loose_tabs','vest'),
            ('loops','retainers','webbing'),('lower','belt_ties','binding'),
            ('red','ribbons','red'),('cinch','flank_bands','webbing'),
            ('anchors','flank_anchors','webbing'),('edges','piping','binding'),
            ('rings','hardware','steel'),('pulls','toggles','blacksteel'),
            ('studs','rivets','metal'),('bars','rollers','steel'),
            ('tail_thread','stitches','thread'),('tail_edges','piping','binding'),
            ('thread','stitches','thread')]:
            self.bins[name]=Cloth(detail,'harness_'+name,group,mat)
            setattr(self,name,self.bins[name])
        self.k=self.breast.step
        self.sizes=detail in ('study','master')
    def parts(self):
        return [b.part() for b in self.bins.values() if b.count]

def frame_at(p,n,t):
    d=pathlen(p)
    def sample(data,at):
        return np.array([np.interp(at*d[-1],d,c) for c in data.T])
    return path_frame(sample(p,t),sample(n,t),unit(sample(p,t+.02)-sample(p,t-.02)))

def tape(b,drawer,p,n,width,thick,*,sewn=True,edge=0.,finish=0.,corner=None):
    # The transverse section has two rounded selvedges. Each edge follows
    # the moving normal all the way over the shoulder.
    thread,edges=(b.tail_thread,b.tail_edges) if drawer is b.tails else (b.thread,b.edges)
    tt,s,r=cut_frame(p,n)
    radius=corner if corner else min(1.75,thick*.41)
    section=profile(width,thick,radius,b.k(2,1,4,1,1))
    sweep(drawer,p,section,n)
    for side in (-1,1):
        if sewn:
            q=p+side*(width*.5-2.25)*s+r*(thick*.5)
            stitch(thread,q,r,.385,4.65)
        if edge and b.detail not in ('mid','far'):
            q=p+side*(width*.5-.72)*s+r*(thick*.5-.84)
            hem(edges,q,r,edge)
    if finish and b.sizes:
        for i in (0,-1):
            end=(p[i]+r[i]*(thick/2)+(1 if i==0 else -1)*tt[i]*3.2)
            m=np.linspace(-width*.5+3.6,width*.5-3.6,10)
            stitch(thread,end+lift(m)*s[i],r[i],.38,4.1)
    return tt,s,r

def loop(b,frame,w,h,thickness=3.35,lift=0.):
    # Strap retainer wraps down at either end of a flat top.
    r=w*.5
    # Continuous 1/4 arcs keep even the small pull retainers from
    # folding into themselves at their two winding corners.
    radius=min(4.55,r*.84)
    a=np.linspace(0.,PI/2.,b.k(7,4,12,3,2))
    corner=xyz(r+3.3-radius*(1.-np.cos(a)),0.,3.9+radius*(np.sin(a)-1.))
    left=corner*[-1.,1.,1.]
    t=np.vstack([[-r-3.3,0,-5.6],left,[0.,0.,4.13],corner[::-1],[r+3.3,0,-5.6]])
    t[:,2]+=lift
    p=place(frame,t)
    n=unit(np.cross(np.gradient(p,axis=0),frame[2]))
    tape(b,b.loops,p,n,h,thickness)

def snaps(b,frame,centers,r=4.6,eye=False):
    for x,z,h in centers:
        press(b.studs,(place(frame,[x,z,h]),*frame[1:]),r,r*.51,eye)

# The two pieces are cut on different bias. The right tail has drawn in at
# the keeper and hangs further out than the tighter left one.
FRONT=CubicSpline([1152,1175,1192,1224,1288,1340,1373,1397,1422,1461,1502,1534,1550],
    [[23,-209],[27,-210.7],[30,-211.5],[36,-211],[48,-214.4],
     [58,-220.6],[66,-224.8],[72,-224.2],[78,-220.6],[88,-206.6],
     [96,-188.0],[103,-169.5],[108,-158.8]])

def breast(z,s,distance=0.):
    x,y=FRONT(z).T
    y+=1.52*g(z,1260.,67.)+1.28*g(z,1380.,40.)
    x=x+(.8 if s<0 else -.5)*g(z,1354.,81.)
    p=xyz(s*x,y,z)
    # Draw the tape across one side of the breast. Its transverse rotation
    # is small but necessary to stay tangent to the raised triangle.
    n=unit(xyz(s*(.07+.117*ease((z-1210.)/217.)),-1.,0.))
    n=cut_frame(p,n)[2]
    return p+n*lift(distance),n

def front(b,s):
    k=b.k
    z=np.linspace(1159.,1544.,k(44,24,72,16,10))
    p,n=breast(z,s)
    tape(b,b.breast,p,n,32.7,4.45,finish=True)
    snaps(b,frame_at(p,n,.155),[(-7.6,0,2.4),(7.6,0,2.4)],4.26,True)
    # Reinforced overlap section. A separate floating end slips through
    # the centre keeper and is only held at the upper end.
    z=np.linspace(1289.+s*3.,1535.,k(30,18,52,11,7))
    t=(z-z[0])/(z[-1]-z[0])
    offset=5.13+14.6*(1.-ease(t/.55))+(4.-1.9*s)*g(t,-.01,.18)
    q,r=breast(z,s,offset)
    q[:,0]+=s*(7.1*g(t,.0,.37)+1.4)
    tape(b,b.tails,q,r,28.7,4.64,edge=.79,finish=True)
    keep=frame_at(q,r,.449)
    loop(b,keep,34.1,17.,3.56,.57)
    mount0=frame_at(p,n,.411)
    # One set of bars lies behind the overlapping return.
    o,xx,uu,nn=mount0
    slider(b.rings,(o+nn*4.1,xx,uu,nn),37.,33.,5.,3.5,False)
    # Fasten stem to the side of the double ring.
    if b.detail!='far':
        z=np.linspace(1154.,1187.,k(9,6,13,4,3))
        path,r=breast(z,s,2.53+1.65*ease((z-1150)/35))
        tape(b,b.lower,path,r,33.45,2.73,finish=True)
    return p,n

def back(b):
    z=np.linspace(1189.,1529.,b.k(43,27,70,16,10))
    p,n=face(.51*np.sin((z-1200)*.025),z,True,8.34+g(z,1479.,21.),True)
    p[:,1]=CubicSpline([1189,1210,1272,1320,1360,1390,1433,1482,1529],
        [94.1,102.1,112.8,122.7,131.3,137.8,137.2,132.1,120.9])(z)
    p[:,0]=0.
    n=np.broadcast_to([0.,1.,0.],p.shape)
    tape(b,b.spine,p,n,35.8,4.,finish=True)
    x=np.linspace(-114.,114.,b.k(31,20,46,14,9))
    p,n=face(x,1526.+.94*np.cos(x/39),True,8.15+3.5*g(x,0,27.),True)
    tape(b,b.bridges,p,n,31.5,4.,finish=True)
    x=np.linspace(-53.,53.,b.k(19,12,26,8,5))
    p,n=face(x,1376.8+1.03*np.cos(x/18.),False,13.85,True)
    tape(b,b.bridges,p,n,30.2,4.1,finish=True)
    for f in (.195,.805):
        snaps(b,frame_at(p,n,f),[(i*8.7,0.,2.1) for i in (-1,1)],4.65)

def shoulder(b,s):
    k=b.k
    t=np.linspace(.015,.995,k(51,30,78,20,14))
    across=.439-.122*ease((t-.63)/.37)
    p,n=saddle(across,t,s,4.6,True)
    tape(b,b.lining,p,n,50.4,9.7,edge=1.,finish=True,corner=3.85)
    pt,r=saddle(across,t,s,11.93+.6*g(t,.4,.22),True)
    # Continue the shoulder strap down the back onto the horizontal yoke.
    u=np.linspace(.01,1.,k(9,6,16,5,4))
    z=1540.-50.4*u
    x=s*(110.5-18.3*u)
    rear,rn=face(x,z,True,8.4+6.*g(z,1527.,20.),True)
    start=np.array([[105.4*s,-175.4,1537.5],[107.65*s,-168.6,1544.4]])
    leads=unit(np.array([[.16*s,-.85,.53],[.16*s,-.78,.61]]))
    path=np.vstack((start,pt,rear[1:]))
    nn=np.vstack((leads,r,rn[1:]))
    a,y,up=tape(b,b.yoke,path,nn,34.6,5.1,finish=True)
    if b.sizes:
        # Crossed box stitches hold the rear end on the transverse band.
        for side in (1,-1):
            ids=np.arange(len(path)-len(rear)+1,len(path)-1)
            q=path[ids]+up[ids]*2.68+side*lift(np.linspace(-14,14,len(ids)))*y[ids]
            stitch(b.thread,q,up[ids],.47,4.26)
    for f in (.15,.752):
        loop(b,frame_at(path,nn,f),39.7,12.8,3.62,.76)
    snaps(b,frame_at(path,nn,.213),[(x,0.,2.53) for x in (-8.6,8.6)],3.15)
    # Suspended slider, front locking tongue, lower pivot. The tab points
    # down the slope of the chest and projects forward past the ring.
    frm=path_frame(start[0]+[0.,-3.9,1.7],leads[0],unit(start[1]-start[0]))
    o,x,z,n=frm
    slider(b.rings,frm,40.4,35.,6.1,4.0,False)
    if b.detail!='far':
        sweep(b.bars,place(frm,[[-19.9,1.,.9],[19.9,1.,.9]]),
              ellipse(k(9,7,12,5,4))*3.13,n)
        # A thin sprung tongue floats clear of the lower arm at its tip.
        q=np.array([[-22.,7.6,9.2],[-15.,7.5,9.7],[-10.,7.,10.1],
                    [-6.,6.3,10.9],[-1.,6.2,11.21],[7.,4.9,11.43],[12.,4.5,11.7]])
        run=place(frm,xyz(0.,q[:,0],q[:,1]))
        top=profile(32.,5.05,1.85,k(2,1,3,1,1))
        dims=xyz(np.array([.32,.43,.61,.85,.982,1.,.93]),1.)
        sweep(b.pulls,run,top[None]*dims[:,None,:],n)
        snaps(b,frm,[(-10.,8.,14.),(10.,8.,14.)],2.2)
    # Small burgundy pull. A broad bend rides over the tape. The free end
    # is twisted toward one edge by gravity and is a different length on each side.
    zz=1453.+4.1*(-s)
    q=[place(frm,[0,-16.,10.8]),place(frm,[0,-23.,12.2]),
        [s*100.4,-203.,1508.4],[s*(98.6-.6*s),-211.5,1491.2],
        [s*(97.1+1.7*s),-217.1,1471.1],[s*(89.6-3.4*s),-221.3,zz]]
    pull=curve(q,k(21,14,34,10,7),smooth=False)
    r=np.linspace(0.,1.,len(pull))
    sweep(b.red,pull,profile(8.,3.6,1.59,k(2,1,3,1,1)),[0.,-1.,0.],
        roll=s*(.55*g(r,.88,.17)-.32*g(r,.39,.24)))
    if b.detail!='far':
        loop(b,frame_at(pull,np.array([0.,-1.,0.])+0.*pull,.14),8.1,5.5,2.51,-1.62)

def around(a,z,s,h):
    rear=a>PI/2
    theta=s*np.where(rear,PI-a,a)
    p,n=drape(theta,z,False,h,True)
    q,r=drape(theta,z,True,h,True)
    return np.where(lift(rear),q,p),np.where(lift(rear),r,n)

def flanks(b,s):
    k=b.k
    for i in range(2):
        # The upper pair rise to the scapulae. The lower one becomes
        # a single continuous tie across the small of the back.
        z=(1246.,1308.)[i]
        length=(2.24,2.25)[i]
        t=np.linspace(0.,1.,k(41,26,69,16,10))
        a=1.288+(length-1.288)*t
        ht=z+1.58*s+(6.4+6*i)*t-1.8*np.sin(PI*t)
        p,n=around(a,ht,s,10.24+1.68*g(t,.76,.225))
        tape(b,b.cinch,p,n,28.85,4.25,finish=True)
        u=np.linspace(0.,1.,k(13,8,25,6,4))
        a=1.087+.364*u
        q,nq=around(a,z+s*1.57+u, s,9.4+5.0*ease(u/.74))
        tape(b,b.anchors,q,nq,28.4,4.1,finish=True)
        loop(b,frame_at(q,nq,.80),30.,9.6,3.45)
        # Side adjusters are turned a quarter turn so the weft loops over
        # their centre bars. Orient each in its own tangent plane.
        x,y,d,r=frame_at(p,n,.977)
        slider(b.rings,(x+r*3.2,d,-y,r),35.4,25.2,4.23,4.35,False)
        if b.detail!='far':
            sweep(b.bars,np.stack((x-17.7*y+r*4.4,x+17.7*y+r*4.4)),
                  ellipse(k(8,6,10,4,4))*2.85,r)
        if i:
            t=np.linspace(0.,1.,k(18,11,25,8,6))
            q,nn=around(2.147+.49*t,ht[-1]+12.7*t,s,10.8-1.53*t)
            tape(b,b.anchors,q,nn,28.7,4.7,finish=True)
    if s>0:
        a=np.linspace(-1.02,1.02,k(52,33,84,20,14))
        p,n=drape(a,1252.8+1.54*a+1.9*np.cos(2.1*a),True,
                   9.65+4.85*g(a,0.,.188)+1.75*g(abs(a),.92,.17),True)
        tape(b,b.bridges,p,n,30.7,4.6,finish=True)

def straps(detail):
    b=Bench(detail)
    back(b)
    for s in (1,-1):
        front(b,s)
        shoulder(b,s)
        flanks(b,s)
    return b.parts()
