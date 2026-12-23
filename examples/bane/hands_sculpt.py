"""Palmar and dorsal relief after subdivision. Positions in mm.

Coordinates follow the shaft of each finger so its folds remain registered to
the corresponding bone. Keep thin relief off the two distant meshes.
"""
import numpy as np


def _g(d,w):
    return np.exp(-np.minimum((d/w)**2,100.))


def _ease(x):
    x=np.clip(x,0.,1.)
    return x*x*(3.-2.*x)


def _furrow(d,w):
    return _g(d,w)-.28*_g(d-1.9*w,1.45*w)-.14*_g(d+1.7*w,1.5*w)


def _palm(x,y,z,normal,rest,detail,sign):
    # Sample larger, quieter shapes on coarser surfaces.
    fine,fuzz={'master':(1.,0.),'study':(.88,1.),'game':(.48,2.),
               'mid':(.20,3.),'far':(0.,4.)}[detail]
    radius=1.7+fuzz
    dorsal=_ease((normal[:,2]+.05)*1.48)*_ease((z-1430)/18.)
    volar=_ease((-normal[:,2]+.04)*1.4)*_ease((1444-z)/18.)
    ulnar=_ease((normal[:,1]-.4)*1.7)
    amount=_ease((x-710)/15.)*_ease((865-x)/22.)
    # The ulna comes to the surface on the outer wrist. The tendon heads
    # emerge on either side of the shallow central hollow.
    h=3.7*_g(x-728,9.)*_g(y+39,8.)
    h+=2.9*_g(x-724,9.)*_g(y+88,9.)
    h-=2.1*_g(x-737,10.)*_g(y+63,16.)
    h-=1.3*_g(x-769,19.)*_g(y+70,21.)
    h+=2.8*_g(x-780,24.)*_g(y+108,12.)
    h+=2.4*_g(x-764,24.)*_g(y+31,13.)
    # Four extensor cords diverge above the metacarpals. Let them sink
    # into the changing angle of the knuckles rather than riding over them.
    t=np.clip((x-720)/111,0.,1.)
    trough=np.zeros_like(x)
    for k,(start,offset,amp,width) in enumerate(((-79,1.4,1.85,4.5),(-67,-.6,2.35,4.3),
                                                 (-57,1.1,2.05,4.1),(-49,-1.3,1.72,4.4))):
        xx,yy,_=rest[k,0]
        u=(x-722)/(xx-722)
        course=start+(yy-start)*u+offset*np.sin(np.pi*t)+.5*sign*np.sin(2*np.pi*t+k)
        across=y-course
        w=width+.82*fuzz
        line=_g(x-(xx-42),49.)*_ease((x-715)/12.)*_ease((xx+10-x)/16.)
        h+=.72*amp*line*(_g(across,w)-.13*_g(across-1.9*w,1.1*w)-.07*_g(across+1.8*w,1.25*w))
        # Extensor hood and the asymmetric bony head beneath it.
        h+=(3.7-.31*k)*_g(x-xx+2.8,12.5)*_g(y-yy,9.4)
        h+=1.5*_g(x-xx-4.5,7.3)*_g(y-yy+2.4,6.4)
        h-=1.5*_g(x-xx-14.,7.5)*_g(y-yy-3.,10.)
        h-=.65*fine*_furrow(x-xx-5.+.027*(y-yy)**2,radius*.7)*_g(y-yy,8.)
        if k<3:
            valley=(yy+rest[k+1,0,1])*.5
            trough+=2.1*_g(x-xx+3.,15.5)*_g(y-valley,6.8)
    h-=.55*trough
    # The first dorsal interosseous fills the triangular space between the
    # thumb and index metacarpals. Subtle transverse veins end before the wrist.
    h+=2.5*_g(y+111+.20*(x-788),9.)*_g(x-788,20.)
    v=y+78.+.37*(x-768)-3.1*np.sin(.088*(x-763)+.4*sign)
    h+=.79*fine*_g(v,radius+1.05)*_g(x-774,35.)
    h+=.60*fine*_g(v-.78*(x-782),radius+1.)*_g(x-799,13.)
    h+=.48*fine*_g(y+47-.12*(x-786)-2.*np.sin(.104*x+sign),radius+.8)*_g(x-778,22.)
    # Thenar and hypothenar pads roll around a hollow. Compression increases
    # across the heel with opposition of the thumb.
    base=3.7*_g(x-759,26.)*_g(y+89+.15*(x-759),18.)
    base+=4.2*_g(x-772,30.)*_g(y+37,13.)
    base-=4.5*_g(x-786,26.)*_g(y+68,20.)
    for k,(cx,cy,_) in enumerate(rest[:4,0]):
        base+=(3.1-.23*k)*_g(x-cx+4,10.)*_g(y-cy,11.5)
        base+=1.8*_g(x-cx+8,13.)*_g(y-cy+9.,10.)
        base-=1.8*fine*_furrow(x-cx-14.+.022*(y-cy)**2,radius+.1)*_g(y-cy,10.)
    arc=y+59.+.012*(x-745)**2
    base-=1.6*fine*_furrow(arc,1.65+fuzz)*_g(x-772,38.)
    base-=1.35*fine*_furrow(x-792+.39*(y+75)+.006*(y+75)**2,1.28+fuzz)*_g(y+82,34.)
    base-=1.78*fine*_furrow(x-808-.17*(y+52)+.004*(y+52)**2,1.45+fuzz)*_g(y+55,34.)
    base-=1.3*fine*_furrow(x-729+.008*(y+66)**2,1.7+fuzz)*_g(y+66,29.)
    base-=.8*fine*_furrow(x-721+.006*(y+61)**2,1.3+fuzz)*_g(y+61,22.)
    lateral=2.6*_g(x-726,10.)*_g(z-1455,9.)
    lateral+=1.4*_g(x-777,31.)*_g(z-1427,13.)
    return amount*(dorsal*h+volar*base+ulnar*lateral)


def _shaft(points,normal,pts,k,detail,frame):
    # Interphalangeal bones project on the back. Fat pads fold under the
    # joints. The folds bend back from the knuckle on their way to the sides.
    fine,extra={'master':(1.,0.),'study':(.82,.36),'game':(.54,1.1),
                'mid':(.11,1.8),'far':(0.,3.)}[detail]
    size=(1.015,1.045,.988,.877,1.24)[k]
    amount=np.zeros(len(points))
    for j in (1,2):
        p,x,y,z=frame(pts,k,float(j))
        dx=(points-p)@x/size
        u=(points-p)@y/size
        up=normal@z
        top=_ease((up+.08)*1.3)
        bottom=_ease((-up+.08)*1.2)
        side=np.maximum(0.,1.-top-bottom)
        strength=1. if j==1 else .68
        # The paired condyles and a low extensor crest between them.
        # Paired bony heads under a thin hood. The index and ring carry
        # greater radial relief, and one side rolls off a little sooner.
        handed=(.18,.07,.16,-.18,-.07)[k]
        bias=1.+handed*np.tanh(u/3.)
        out=1.14*bias*_g(dx+.4+.09*u,5.5)*_g(np.abs(u)-4.5,3.95)
        out+=.63*_g(dx+6.5,10.)*_g(u,3.5)
        out-=.65*_g(dx+8.,3.6)*_g(np.abs(u)-5.,3.8)
        out-=.29*_g(dx-8.,4.6)*_g(u,6.)
        bend=dx+.027*u**2+.065*(k-1.7)*u+.26*np.sin(.59*u+2.4*k)
        ridge=_furrow(bend-1.4,.99+extra)+.72*_furrow(bend+2.1,1.05+extra)
        ridge+=.46*_furrow(bend+4.9+.09*u,.85+extra)*_g(u-2.,5.)
        out-=.43*fine*ridge*_g(u,7.)*(.91+.15*np.sin(.47*u+.72*k+dx*.22))
        # Deepest palmar crease lies a little proximal to the pivot.
        fold=dx-.019*u**2+.055*u+1.3
        pad=.75*_g(dx+9.,5.)*_g(u,7.5)
        pad-=fine*(.84*_furrow(fold,1.39+extra)+.47*_furrow(fold+3.5,1.18+extra))*_g(u,7.2)
        ligament=.59*bias*_g(dx+.6,4.6)-.32*_g(dx-7.3,3.6)
        # Keep skin around the nail and its free edge independent.
        hold=_ease((7.-dx)/3.5) if j==2 else 1.
        amount+=size*strength*hold*(top*out+bottom*pad+side*ligament)
    return amount


def sculpt(xyz,tri,regions,rest,detail,sign,frame,normals):
    n=normals(xyz,tri)
    x,y,z=xyz.T
    d=_palm(x,y,z,n,rest,detail,sign)
    which=np.zeros(len(xyz),dtype=int)
    np.maximum.at(which,tri.ravel(),np.repeat(regions//2,3))
    for k,pts in enumerate(rest):
        ids=np.flatnonzero(which==k+1)
        d[ids]+=_shaft(xyz[ids],n[ids],pts,k,detail,frame)
    return xyz+d[:,None]*n


def tint(xyz,n,rest,sign,frame,mat):
    """Linear colour factors for capillaries, extensor veins, pads and nails.

    Each anatomical point has the same colour on both sides of a UV cut.
    Taper the local changes back to white before the shared wrist loop.
    """
    p=xyz*[sign,1.,1.]
    x,y,z=p.T
    if mat:
        k=mat-1
        o,dx,dy,_=frame(rest[k],k,2.56)
        u,v=(p-o)@dx,(p-o)@dy
        # The free tip has no skin beneath it. The root is slightly paler
        # over the crescent of the matrix, deeper pink toward the side folds.
        dv=v/np.abs(v).max()
        t=(u-u.min())/np.ptp(u)
        white=_ease((t+.067*dv**2-.837)/.122)
        moon=_ease((.257-t-.295*dv**2)/.121)
        edge=_ease((np.abs(dv)-.63)/.37)
        blood=(1.-white)*(1.-.63*moon)*(.82+.17*edge)
        proximal=_ease((.28-t)/.24)
        return (np.ones_like(p)-blood[:,None]*[.189,.361,.307]
                -edge[:,None]*[.072,.099,.105]
                -proximal[:,None]*[.048,.053,.044]).clip(0.,1.)
    n=n*[sign,1.,1.]
    seen=_ease((x-706.)/27.)
    top=_ease((n[:,2]+.08)*1.25)
    palm=_ease((-n[:,2]+.12)*1.16)
    # Carry the two small crossing vessels along the sculpted dorsal relief.
    v=y+78.+.37*(x-768)-3.1*np.sin(.088*(x-763)+.4*sign)
    veins=_g(v,2.62)*_g(x-774,36.)+.66*_g(v-.78*(x-782),2.83)*_g(x-799,13.)
    veins+=.67*_g(y+47-.12*(x-786)-2.*np.sin(.104*x+sign),2.24)*_g(x-778,23.)
    veins*=top
    warm=palm*(.57*_g(x-766,27.)*_g(y+94,23.)+.52*_g(x-785,40.)*_g(y+37,16.))
    warm+=.36*palm*_g(x-831.,15.)*_g(y+73.,57.)
    dry=top*(.5*_g(y+91,11.)+.4*_g(y+49,16.))*_g(x-770.,37.)
    for k,pts in enumerate(rest):
        s=(1.015,1.045,.988,.877,1.24)[k]
        if k<4:
            ex,ey,ez=pts[0]
            warm+=top*_g(x-ex,12.4)*_g(y-ey,10.3)*(.84-.028*k)
            dry+=top*_g(x-ex+1.8,9.4)*_g(y-ey-1.3,7.3)
        for j in (1,2):
            o,dx,dy,dz=frame(pts,k,float(j))
            u=(p-o)@dx/s
            v=(p-o)@dy/s
            h=(p-o)@dz/s
            up=n@dz
            reach=_g(v,9.8)*_ease((17.-np.abs(h))/5.)
            # Preserve a quieter shaft between the warmer knuckles.
            # Asymmetric lateral vessels and short pressure creases
            # survive the coarser game geometry as vertex colour.
            warm+=_g(u,7.8)*reach*(.71+.28*up)
            warm+=.27*_g(u+1.6,6.5)*_g(np.abs(v)-7.,4.)*_g(h-7.,5.)
            warm+=.22*_g(u-3.,5.)*_g(v-(k%2*2.-1.)*6.,3.4)*_g(h-4.,7.)
            crease=_g(u+.022*v*v+2.,1.54)+.8*_g(u+.027*v*v-1.3,1.23)
            dry+=1.14*crease*reach*_ease((up-.07)*1.34)
            dry+=.37*_g(u+5.,3.4)*_g(v,6.1)*_g(h-10.,4.2)
        o,dx,dy,dz=frame(pts,k,2.56)
        u,v,h=((p-o)@e/s for e in (dx,dy,dz))
        pad=_g(u-5.,10.)*_g(v,11.)*_g(h+2.,16.)
        warm+=1.05*pad
        rim=_g(u+4.8,2.6)+_g(np.abs(v)-6.2,2.1)*_g(u,6.2)
        warm+=.70*rim*_g(v,9.4)*_g(h-7.,4.)
        dry+=.48*rim*_g(v,9.1)*_g(h-7.,3.)
    pigment=(warm[:,None]*[.105,.264,.240]+dry[:,None]*[.103,.106,.094]
             +veins[:,None]*[.132,.061,.025])
    return (1.-seen[:,None]*pigment).clip(0.,1.)
