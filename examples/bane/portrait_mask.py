"""Phase C. The rigid face assembly, independent of the anatomy program.

Upper tubes fold over the nose, lower ones turn up from the chin. Each
coupling and corrugation is a change in section along a continuous sweep.
The grille and two cheek windows are through-holes with their own returns.
"""
import numpy as np
from frame import SIDES
from portrait_planes import g, ramp
from portrait_mask_panels import plate_set, grille, crown, side, front, rear, _T, _SPAN, under_chin, gasket, yoke, brow_pad, nose_pad
from portrait_mask_tools import plate, path_spline, radial_profile, turn, tube, rivet, together, size, unit


_UPPER = [
    [(6.72,-193.1,1739.5),(6.82,-204.,1729.1),(6.91,-211.,1718.),
     (7.0,-212.2,1706.),(7.4,-208.8,1698.6),(7.8,-196.3,1693.1)],
    [(19.8,-191.1,1736.3),(20.,-201.9,1727.2),(20.6,-207.7,1714.),
     (21.1,-208.1,1705.6),(21.7,-204.5,1699.1),(22.0,-191.0,1695.1)],
]
_LOWER = [
    [(7.2,-189.0,1631.7),(7.2,-199.8,1639.),(7.0,-204.,1650.),
     (6.8,-204.7,1659.3),(6.9,-201.,1665.),(7.1,-191.2,1669.2)],
    [(22.8,-182.4,1632.1),(22.3,-194.7,1639.),(21.9,-199.6,1648.1),
     (21.2,-198.8,1657.),(20.3,-195.1,1663.),(19.6,-186.5,1668.5)],
]


def _bank(detail,name,s):
    out,collars = [],[]
    n = size(detail,18,12,28,7,6)
    for zone,paths in (("upper",_UPPER),("lower",_LOWER)):
        for i,p in enumerate(paths):
            key = name+"_"+zone+("_medial" if not i else "_lateral")
            curve,length = path_spline(np.array(p)*[s,1.,1.])
            start = 11./length
            stop = 1.-10./length
            ribs = round((length-21.)/2.04)
            # Rings soften towards the flared ends. A lower axial count at
            # distance keeps the curvature and a clean seat at both collars.
            # Keep a reduced set of actual grooves at the middle level.
            # Use broad, nearly equivalent mean sections on the far mesh.
            if detail=="mid":
                ribs = round(ribs*.64)
            mid = size(detail,5*ribs,3*ribs,7*ribs,2*ribs,7)
            b = np.linspace(0.,1.,mid+1)
            r = np.ones_like(b)*5.67
            shade = np.full_like(b,.91)
            if detail!="far":
                ridge = .5-.5*np.cos(2.*np.pi*ribs*b)
                amplitude = .76 if detail=="mid" else .85
                r = 5.665+amplitude*(ridge-.5)
                shade = .64+.36*ridge
            a = np.array([[0.,.82],[.12,1.03],[.32,1.09],[.54,1.08],
                          [.64,1.15],[.84,1.15],[.92,1.07]])
            if detail=="game":
                a = a[[0,2,4,5,6]]
            elif detail in ("mid","far"):
                a = a[[0,5]]
            t = np.r_[start*a[:,0],start+(stop-start)*b,1.-(1.-stop)*a[::-1,0]]
            r = np.r_[5.56*a[:,1],r,5.56*a[::-1,1]]
            w = np.r_[.78+.21*a[:,0],shade,.78+.21*a[::-1,0]]
            cuts = [(0,len(a),key+"_cap","blacksteel"),
                    (len(a),len(a)+mid,key,"metal"),
                    (len(a)+mid,len(t)-1,key+"_heel","blacksteel")]
            cap,pipe,heel = turn(key,"metal",curve(t),r,n,cut=cuts,shade=w)
            out.append(pipe)
            collars.extend((cap,heel))
    out.append(together(name+"_sockets","blacksteel",collars))
    return out


def _rails(detail,name,s):
    # Outer braces frame each half of the hose bank. The lower pivot meets
    # the turned-up edge of the cheek plate just beneath its open window.
    outer = [(30.5,-181.,1728.4),(36.,-188.,1721.2),(44.,-189.,1705.),
             (52.,-179.,1685.),(58.,-167.,1667.),(59.4,-157.,1659.4),(57.,-149.,1657.)]
    inner = [(27.,-190.6,1719.),(32.,-197.8,1713.1),(36.,-199.,1702.),
             (37.5,-194.5,1691.3),(37.7,-184.,1683.2),(37.,-176.5,1682.4)]
    lower = [(31.,-180.,1661.),(36.,-187.,1656.),(41.,-185.6,1644.8),
             (46.,-177.2,1638.),(50.5,-165.,1639.),(48.1,-156.,1645.7)]
    out,sleeves = [],[]
    for rail,p,r,mat in (("cheek_bar",outer,[5.1,5.8,5.4,4.95,5.1,5.8,5.6],"steel"),
                         ("side_tube",inner,[4.0,5.1,4.8,4.8,5.2,4.5],"blacksteel"),
                         ("chin_bar",lower,[5.2,6.1,5.5,4.66,4.57,5.05,4.9],"steel")):
        rings,sides = (19,14) if detail in ("mid","far") else (25,17)
        out.append(tube(name+"_"+rail,mat,np.asarray(p)*[s,1.,1.],r,detail,rings=rings,sides=sides))
        guide,length = path_spline(np.asarray(p)*[s,1.,1.])
        profile = radial_profile(guide,r)
        for pos in {"cheek_bar":(.18,.76),"chin_bar":(.292,.77),"side_tube":(.425,.79)}[rail]:
            t = pos+np.array([-4.2,-3.6,-2.7,2.7,3.6,4.2])/length
            rr = profile(t)
            rr += [.29,.78,1.06,1.06,.78,.29]
            if detail in ("mid","far"):
                t,rr = t[[0,2,3,5]],rr[[0,2,3,5]]
                rr[[0,3]] += .33
            sleeves.append(turn("sleeve","metal",guide(t),rr,size(detail,14,10,20,8,6)))
    out.append(together(name+"_ferrules","metal",sleeves))
    # Only the top of the outer brace has an independent pivot. Its
    # bottom and the chin brace fit into the turned jaw seats below.
    out.append(rivet(name+"_pivots","metal",[s*40.6,-183.8,1723.2],
                     [s*.81,-.52,.28],6.65,detail))
    sockets,collars = [],[]
    for u,z,r in [(64.,1657.,7.75),(53.,1646.,7.25)]:
        o = side(u,z,0.,s)
        axis = side(u,z,1.,s)-o
        sockets.append(rivet("seat","steel",o,axis,r,detail,
                       [(-.29,.84),(-.14,1.),(.23,1.),(.39,.93),(.47,.78)]))
        collars.append(rivet("ring","metal",o+r*.457*axis,axis,r*.83,detail,
                       [(-.06,.86),(.03,.99),(.27,.99),(.38,.79)]))
    out.append(together(name+"_jaw_seats","steel",sockets))
    out.append(together(name+"_jaw_rings","metal",collars))
    out.append(yoke(name,s,detail))
    return out


def _cables(detail,name,s):
    span = _T[-3]-1.
    count = size(detail,411,247,575,93,37)
    a = np.linspace(0.,span,count)
    x = s*(_SPAN(a)-3.5)
    v = crown(x,a,3.37+1.13*ramp(a,31.,14.))
    ribs = 46 if detail=="mid" else 82
    r = np.ones_like(a)*4.97
    shade = np.ones_like(a)*.9
    if detail!="far":
        wrap = .5+.5*np.cos(ribs*2.*np.pi*a/span)
        r += .46*wrap
        shade = .63+.36*wrap
    r += .55*ramp(a,54.,9.)
    trim = turn(name+"_crown_rail","crown",v,r,size(detail,14,12,22,7,6),shade=shade)
    bands = []
    for j,(w,h) in enumerate([(5.4,14.),(50.,15.7),(102.,14.1),(_T[10],8.),(_T[13],7.),(_T[-4],14.)]):
        p = np.array([-.50,-.43,-.29,.29,.43,.50])*h+w
        curve = crown(s*(_SPAN(p)-3.5),p,3.37+1.13*ramp(p,31.,14.))
        rr = np.array([5.29,5.79,5.99,5.99,5.79,5.29])+.56*ramp(p,54.,9.)
        band = turn("band","metal",curve,rr,size(detail,14,10,22,8,6))
        if 0<j<5:
            # Blued clamp sleeves, rubbed back at their rolled shoulders.
            ring = np.abs(np.linspace(-1.,1.,len(p)))
            shade = .67+.33*ring**3
            sleeve = np.repeat(shade,size(detail,14,10,22,8,6)+1)
            band.colors *= np.array([.16,.24,.33])
            band.colors[:len(sleeve)] *= sleeve[:,None]
        bands.append(band)
    # A turned ferrule on the terminal, swept into its nape keeper.
    end = crown(s*(_SPAN(span)-3.5),span,3.37)
    cap = end+np.array([.32*s,-1.61,-.6])
    coupler = rivet(name+"_terminal","blacksteel",cap,[.13*s,-.89,-1.],6.37,detail,
                    [(-.72,.81),(-.54,.95),(-.38,.96),(-.27,.92),
                     (.13,.92),(.23,1.),(.52,1.),(.67,.92),(.84,.62)])
    return [trim,together(name+"_rail_clips","metal",bands),coupler]


def _straps(detail,name,s):
    def project(u,z,h):
        return side(u,z,h,s)
    anchor = [(124.,1732.),(120.,1725.),(123.,1705.),(134.,1693.),(161.,1699.),
              (176.,1705.),(181.,1738.),(176.,1774.),(163.,1780.),
              (153.,1774.),(146.,1751.)]
    bracket = [(149.,1742.),(148.,1727.),(157.,1719.),(182.,1721.),
               (193.,1731.),(192.,1747.),(174.,1740.),(157.,1739.)]
    clamp = [(101.,1732.),(105.,1724.),(127.,1740.),(124.,1751.)]
    out = [plate(name+"_anchor","steel",detail,project,anchor,thick=3.64,
                 bevel=.88,corner=3.2,h=2.6,step=2.49 if detail=="far" else 4.0,flip=s<0),
           plate(name+"_buckle","metal",detail,project,bracket,thick=3.58,
                 bevel=.92,corner=3.3,h=5.14,step=3.5,flip=s<0),
           plate(name+"_clamp","metal",detail,project,clamp,thick=3.3,
                 bevel=.79,corner=2.7,h=3.36,step=3.2,flip=s<0)]
    washers,heads = [],[]
    for u,z,h,r in [(170.,1731.,5.16,6.1),(105.,1702.5,.08,4.75),(105.,1683.,.08,3.18)]:
        origin = side(u,z,h,s)
        axis = side(u,z,h+1.,s)-origin
        washers.append(rivet("washer","metal",origin,axis,r,detail))
        heads.append(rivet("stud","blacksteel",origin+r*.48*axis,axis,r*.51,detail))
    out.append(together(name+"_washers","metal",washers))
    out.append(together(name+"_screws","blacksteel",heads))
    serrations = []
    for i in range(5):
        a = 1722.+i*4.21
        b = 130.5+i*1.52
        edge = [(b,a),(b+14.,a+5.2),(b+13.6,a+6.75),(b-.4,a+1.51)]
        serrations.append(plate("tooth","blacksteel",detail,project,edge,
                          thick=1.69,bevel=.35,corner=.53,h=3.61,step=3.6,flip=s<0))
    out.append(together(name+"_adjuster","blacksteel",serrations))
    def back(u,z,h):
        return rear(u*s,z,h)
    keeper = [(17.,1757.),(20.,1743.),(27.,1729.),(35.,1720.),
              (53.,1716.),(61.,1725.),(53.,1737.),(42.,1740.),
              (36.,1748.),(34.,1758.)]
    out.append(plate(name+"_nape_keeper","metal",detail,back,keeper,
                     thick=5.84,bevel=1.08,corner=3.42,h=5.64,step=3.3,flip=s>0))
    center = back(44.,1728.,5.66)
    out.append(rivet(name+"_nape_lock","blacksteel",center,
                     back(44.,1728.,6.66)-center,4.8,detail))
    out.append(gasket(name,s,detail))
    return out


def _headband(detail):
    # One shallow saddle joins both rails above the glabella. The two
    # clasps farther back each retain their own short screw tab.
    saddle = [(-13.,42.4),(-3.2,42.9),(3.2,42.9),(13.,42.4),
              (14.8,57.5),(4.,56.8),(-4.,56.8),(-14.8,57.5)]
    plates = [plate("saddle","blacksteel",detail,crown,saddle,thick=4.95,
                    bevel=.73,corner=1.9,h=4.4,step=2.9)]
    for s in (-1,1):
        bend = np.array([(10.8,96.9),(23.7,95.1),(25.2,108.8),
                         (11.9,107.7)])*[s,1.]
        plates.append(plate("tab","blacksteel",detail,crown,bend,thick=3.66,
                            bevel=.71,corner=1.9,h=3.2,step=2.9))
    out = [together("crown_tabs","blacksteel",plates)]
    bridge = [(-10.2,1749.8),(0.,1748.3),(10.2,1749.8),(13.2,1753.),(11.,1758.1),
              (-11.,1758.1),(-13.2,1753.)]
    out.append(plate("bridge","blacksteel",detail,front,bridge,
                     thick=5.2,bevel=1.31,corner=3.1,h=5.1,step=2.4))
    bolts = []
    for w in (46.6,53.4):
        p = crown(0.,w,4.42)
        bolts.append(rivet("bolt","metal",p,crown(0.,w,5.42)-p,1.98,detail))
    for s in (-1.,1.):
        for x,w,r,h in [(14.,102.,1.91,3.19),
                        (21.,127.,1.88,.1),(18.,249.,1.87,.1),(13.,308.,1.75,.23)]:
            p = crown(s*x,w,h)
            bolts.append(rivet("bolt","metal",p,crown(s*x,w,h+1.)-p,r,detail))
    for z in (1718.,1748.,1773.):
        p = rear(0.,z,.42)
        bolts.append(rivet("bolt","metal",p,[0.,1.,0.],1.78,detail))
    out.append(together("crown_rivets","metal",bolts))
    return out


def costume(detail):
    out = [*plate_set(detail),*grille(detail),under_chin(detail),*_headband(detail),
           brow_pad(detail),nose_pad(detail)]
    for name,s in SIDES.items():
        out.extend(_bank(detail,name,s))
        out.extend(_rails(detail,name,s))
        out.extend(_cables(detail,name,s))
        out.extend(_straps(detail,name,s))
    return out
