"""The carrier pattern is cut around the axillae with two unbroken shoulder bridges.

World millimetres. Front and back each use their own azimuth increasing
towards anatomical left. Bindings follow the actual free edges.
"""
import numpy as np
from scipy.interpolate import PchipInterpolator, CubicSpline
from vest_tools import Cloth,shape,lift,dot,xyz,unit,PI,sweep,ellipse,ease,g,profile,curve

# z, lateral extent, y-centre, anterior and posterior radii, section power
_BASE=PchipInterpolator(
    [1150,1176,1190,1213,1255,1300,1340,1360,1392,1420,1462,1495,1515,1540,1565],
    [[176,-55,137,135,2.18],[182,-56,141,141,2.21],[189,-56,143,145,2.28],
     [187,-55,144,146,2.32],[192,-52,145,150,2.36],[206,-47,151,155,2.43],
     [214,-43,159,159,2.48],[218,-41,168,163,2.53],[225,-38,176,166,2.6],
     [228,-36,173,165,2.62],[228,-35,162,161,2.64],[224,-34,150,155,2.58],
     [220,-34,139,150,2.51],[215,-32,130,140,2.5],[210,-30,121,123,2.45]])

def torso(a,z,rear=False):
    a,z=np.broadcast_arrays(a,z)
    r,cy,rf,rb,n=np.moveaxis(_BASE(z),-1,0)
    si,co=np.sin(a),np.maximum(0.,np.cos(a))
    scale=(abs(si)**n+co**n)**(-1/n)
    x=r*si*scale
    s=np.tanh(x/28.)
    # The hem expands to a soft roll immediately above the belt. Minor
    # folds radiate from side cinches and stop as the cloth stretches.
    h=1194+2.2*np.sin(a*7.3)+1.1*np.sin(a*15.+(.2 if rear else 1.6))
    dr=1.55*g(z,h+6,7.3)-1.55*g(z,h,4.1)
    dr+=1.15*np.sin(18.*a+s*.033*(z-1200)+.47)*g(z,1209,31)
    dr-=2.8*g(z,1262+24*np.sin(a*2+.8),8)*g(abs(a),1.17,.23)
    dr+=3.1*g(z,1274+24*np.sin(a*2+.8),9)*g(abs(a),1.13,.31)
    dr-=2.35*g(z,1318-41*(abs(a)-1.1),7)*g(abs(a),1.1,.39)
    dr+=1.9*g(z,1328-42*(abs(a)-1.),8)*g(abs(a),1.14,.4)
    dr+=.95*np.sin(7.7*a+.1)*g(z,1410,71)
    dr*=ease((1.57-abs(a))/.27)*ease((1540-z)/34)
    t=1 if rear else -1
    y=cy+t*((rb if rear else rf)*co*scale+dr*co)
    return xyz(x+dr*si,y,z)

def drape(a,z,rear=False,relief=0.,normal=False):
    p=torso(a,z,rear)
    x=torso(a+.0001,z,rear)-torso(a-.0001,z,rear)
    y=torso(a,z+.04,rear)-torso(a,z-.04,rear)
    n=unit(np.cross(x,y))*(-1 if rear else 1)
    p=p+n*lift(relief)
    return (p,n) if normal else p

def angle(x,z):
    # Inverse of the undeformed radial pattern on one half of the carrier.
    rx,cy,rf,rb,n=np.moveaxis(_BASE(z),-1,0)
    t=x/rx
    c=np.maximum(0.,1-abs(t)**n)**(1/n)
    return np.arctan2(t,c)

def face(x,z,rear=False,relief=0.,normal=False):
    return drape(angle(x,z),z,rear,relief,normal)

def inner_x(z,rear):
    if rear:
        return 82.+.072*(z-1462.)
    t=(z-1462.)/78.
    # Clipped rather than pointed vee.
    return 13.+43.*t+5.4*(1.-np.exp(-t*11.))

def outer_x(z,rear):
    t=(z-1462.)/78.
    return 159.3-4.*np.sin(PI*t)+(-.7*t if rear else 1.8*t)

def upper_x(u,z,rear):
    return inner_x(z,rear)*(1.-u)+outer_x(z,rear)*u

def arm_cut(q,rear):
    # Unit pattern height 0..1, tangent horizontal under arm, vertical at front and back.
    z=1340.+122.*q
    a=angle(outer_x(1462.,rear),1462.)
    v=(np.sqrt(q+.025)-np.sqrt(.025))/(np.sqrt(1.025)-np.sqrt(.025))
    return a+(.5*PI-a)*np.maximum(0.,1.-v*.93-.07*q)**1.87

# Fitted shoulder line from the front collar to the nape. Sample stations
# interpolate points on the actual outer skin at the two breaks.
KNOTS=np.array([0.,.087,.18,.29,.4,.506,.61,.71,.8,.895,1.])
def saddle(u,t,s,rad=0.,norm=False):
    u,t=np.broadcast_arrays(u,t)
    def arch(v):
        x0=upper_x(v,1540.,False)
        x1=upper_x(v,1540.,True)
        a=face(x0,1540.)
        b=face(x1,1540.,True)
        def section(k):
            # x inner edge, x outer edge, y inner and outer, z inner and outer
            xi,xo,yi,yo,zi,zo=k
            return xyz(s*(xi+(xo-xi)*v),yi+(yo-yi)*v,zi+(zo-zi)*v+5*v*(1-v))
        a[...,0]*=s
        b[...,0]*=s
        pts=np.stack([a,*[section(row) for row in
              ((75,161,-135,-116,1561,1555),(89,161,-113,-98,1576,1569),
               (98,161,-86,-78,1590,1580),(101,162,-59,-54,1596,1586),
               (102,161,-31,-30,1598,1589),(101,161,-2,-6,1595,1585),
               (99,161,25,17,1590,1579),(96,160,52,39,1582,1570),
               (92,159,76,62,1566,1558))],b])
        spline=CubicSpline(KNOTS,pts,axis=0)
        i=np.clip(np.searchsorted(KNOTS,t,side='right')-1,0,len(KNOTS)-2)
        ix=(i.ravel(),np.arange(i.size))
        c=spline.c.reshape(4,len(KNOTS)-1,-1,3)
        c0,c1,c2,c3=[c[j][ix].reshape(*i.shape,3) for j in range(4)]
        w=lift(t-KNOTS[i])
        return ((c0*w+c1)*w+c2)*w+c3, (3*c0*w+2*c1)*w+c2
    p,dt=arch(u)
    du=arch(u+.0001)[0]-arch(u-.0001)[0]
    n=unit(np.cross(du,dt))*s
    p=p+lift(rad)*n
    return (p,n) if norm else p

def base(detail):
    body=Cloth(detail,'vest_carrier','carrier','vest')
    piping=Cloth(detail,'vest_tape','edge_binding','binding')
    flanks={}; neck={}; hem={}
    def dims(*values): return body.step(*values)
    a,b,c,d,e,h=(dims(*v) for v in ((16,10,25,6,4),(23,13,36,7,4),(11,7,18,4,3),
                    (28,17,47,10,7),(14,8,22,5,3),(40,24,62,14,9)))
    # Branches are chart boundaries only, with duplicate UV vertices and
    # exactly coincident positions. Pipe the border after collecting edge loops.
    for side in (-1,1):
        for rear in (False,True):
            reverse=side<0 if not rear else side>0
            nc=c if rear else max(2,c//4)
            ai=angle(inner_x(1462.,rear),1462.,)
            af=angle(outer_x(1462.,rear),1462.)
            u=np.linspace(0,1,b+1)
            fraction=np.r_[np.linspace(0,ai/af,nc,endpoint=False),
                 angle(upper_x(u,1462.,rear),1462.)/af]
            # Give the narrow front centre near-uniform spacing below the V.
            standard=np.linspace(0.,1.,len(fraction))
            q=np.linspace(0,1,d+1)[1:,None]
            r=q*(.38+.62*q)
            az=arm_cut(r,rear)
            uw=standard[None,:]+(fraction-standard)[None,:]*ease(q)
            z=np.broadcast_to(1340.+122.*r,uw.shape)
            low=np.linspace(1175.,1340.,a+1)
            a0=side*np.vstack((np.tile(standard*PI*.5,(a+1,1)),uw*az))
            z0=np.vstack((np.broadcast_to(low[:,None],(a+1,len(fraction))),z))
            small=drape(a0,z0,rear,normal=True)
            p,n=small
            body.grid(p,xyz(a0*181,z0),reverse=reverse)
            hem[side,rear]=p[0],n[0]
            z1=np.linspace(1462.,1540.,e+1)[:,None]
            x1=side*upper_x(u[None,:],z1,rear)
            top,tn=face(x1,z1,rear,normal=True)
            body.grid(top,xyz(angle(x1,z1)*181,z1),reverse=reverse)
            flanks[side,rear]=np.vstack((p[a:,-1],top[1:,-1])),np.vstack((n[a:,-1],tn[1:,-1]))
            if not rear:
                neck[side,False]=np.vstack((p[-1,:nc],top[:,0])),np.vstack((n[-1,:nc],tn[:,0]))
        v=np.r_[np.linspace(0,.8,h-h//5,endpoint=False),np.linspace(.8,1,h//5+1)]
        p,n=saddle(u[None,:],v[:,None],side,norm=True)
        body.grid(p,reverse=side<0)
        flanks[side,None]=(p[:,-1],n[:,-1])
        # Inside the back strap a curved tab fills the collar. Its edges
        # share positions with the shoulder patch along the last fifth.
        t=np.linspace(0.,1.,c+1)[None,:]
        v1=v[-(h//5+1):][::-1,None]
        z1=np.linspace(1462.,1540.,e+1)[:,None]
        aa=np.linspace(0.,1.,c+1)[None,:]*angle(inner_x(z1,True),z1)
        tab=torso(side*aa,z1,True)
        body.grid(tab,xyz(side*aa*181,z1),reverse=side>0)
        join=saddle(0.,v1,side)
        height=1540.+(1.-v1)/.2*(38.+7.*t*t)
        tab2=torso(side*t*angle(abs(join[...,0]),height),height,True)
        diff=join-tab2[:,-1:]
        tab2+=diff*lift(t**2)
        # Smooth across back, including the centre where the Y webbing will sit.
        body.grid(tab2,reverse=side>0)
        tn=unit(-side*np.cross(np.gradient(tab2,axis=1),np.gradient(tab2,axis=0)))
        neck[side,True]=tab2[-1],tn[-1]
        neck[side,None]=p[:h-h//5+1,0],n[:h-h//5+1,0]

    def bind(paths,width,depth):
        pos=[]; ns=[]
        for obj,rev in paths:
            p,n=obj
            if rev: p,n=p[::-1],n[::-1]
            pos.append(p[:-1]); ns.append(n[:-1])
        p=np.vstack(pos)
        nn=np.vstack(ns)
        # Plaited edging folds around both faces and meets underneath.
        section=ellipse(dims(10,8,16,6,5),-.5*PI)*[width/2,depth/2]
        sweep(piping,p-nn*1.8,section,nn,loop=True)
    for s in (-1,1):
        bind([(flanks[s,False],False),(flanks[s,None],False),(flanks[s,True],True)],13.,10.4)
    bind([(neck[1,False],False),(neck[1,None],False),(neck[1,True],True),
          (neck[-1,True],False),(neck[-1,None],True),(neck[-1,False],True)],12.,10.4)
    bind([(hem[1,False],False),(hem[1,True],True),(hem[-1,True],False),(hem[-1,False],True)],11.,9.)
    outside=body.part()
    # Make the lining continuous across all joined panels by offsetting
    # welded smooth surface normals. Folded tape covers the free edges.
    inside=Cloth(detail,"vest_lining","carrier","lining")
    inside.append(outside.vertices-outside.normals*4.2,outside.faces,outside.uv*100,reverse=True)
    return [outside,inside.part(),piping.part()]

def lining_pad(detail):
    """Turned padding sewn into the underside of the carrier at the shoulder."""
    b=Cloth(detail,"vest_cushions","carrier","lining")
    t=np.linspace(.14,.908,b.step(38,28,61,18,13))
    # Vary the height behind the crest of the shoulder with the extra room
    # in the rear saddle. Leave the front free of the clavicular seam.
    q=profile(53.,10.,3.05,b.step(3,2,4,2,2))
    h=6.2+6.1*ease((t-.53)/.235)+2.3*g(t,.269,.082)
    h*=.34+.66*ease((t-t[0])/.114)*ease((t[-1]-t)/.08)
    if detail=='far':h*=.58
    for s in (1,-1):
        u=.517-s*q[None,:,0]/62.
        pad=saddle(u,t[:,None],s,-3.3)
        pad[:,:,2]-=(.5-q[:,1]/10.)*h[:,None]
        b.grid(pad)
        for end in (0,-1):
            p=pad[end,:-1]
            m=len(p)
            half=m//4
            tr,tl,bl,br=half-1,half,3*half-1,3*half
            f=[(tr,tl,br),(br,tl,bl)]
            for _ in range(half-1):
                f.extend(((tl,tl+1,bl),(bl,tl+1,bl-1),
                          (tr,br,tr-1),(tr-1,br,br+1)))
                tr-=1;tl+=1;bl-=1;br+=1
            b.append(p,f,q[:-1],reverse=end==0)
    return b.part()


def costume(detail):
    from vest_panels import panels
    from vest_belt import belts
    from vest_webbing import straps
    return base(detail)+[lining_pad(detail)]+panels(detail)+belts(detail)+straps(detail)
