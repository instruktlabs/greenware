"""The hands. Sizes and joints come from frame.py.

One open wrist ring leads to a shared palm, thumb web and four finger
sockets. Fingernails use the same edge positions as the surrounding folds.
All authoring dimensions are in millimetres in the shared standing frame.
"""
from __future__ import annotations
import numpy as np
from frame import DETAIL, SIDES, seam
from surface import Part
from hands_mesh import Cage, unit, normals, stitch, triangles, chart, palm_chart
from hands_sculpt import sculpt, tint


DIGITS = ('index','middle','ring','little','thumb')
_THUMB_FINAL = np.array([[35.,-35.,-39.],[19.,8.,-28.],[16.,21.,-5.]])
# First, second, third pivots and most distal skin point. For the thumb
# these are CMC, MCP and IP. Lift index, let the ulnar side drop and curl.
_REST = np.array([
    [(827,-111,1441), (875,-122,1437), (901,-129,1428), (922,-136,1422)],
    [(832,-84,1440),  (882,-90,1431),  (909,-94,1420),  (931,-97,1410)],
    [(826,-57,1434),  (872,-58,1420),  (898,-57,1409),  (919,-55,1400)],
    [(814,-33,1426),  (851,-29,1413),  (872,-26,1403),  (889,-23,1394)],
    [(741,-89,1437),  (773,-135,1415), (791,-155,1403), (804,-174,1396)],
],dtype=float)


def _rest(side):
    p=_REST.copy()
    if side<0:
        # Relax the braced thumb a little less and let the middle finger dip.
        p += np.array([[0,1,-1],[-.6,2,-1.9],[0,1,-1],[.7,-1,1],[-1,-1,1.1]])[:,None,:] * np.array([0,.38,.7,1])[None,:,None]
    return p


def _names(side,digit):
    return tuple(f"{side}_{digit}_{i:02d}" for i in (1,2,3))


def joints():
    """Bone origins in the frame of frame.JOINTS."""
    return {bone:tuple(v*[s,1,1]) for side,s in SIDES.items()
            for name,pts in zip(DIGITS,_rest(s))
            for bone,v in zip(_names(side,name),pts)}


def tips():
    """End positions beyond the distal phalanges, keyed by distal bone."""
    return {_names(side,name)[-1]:tuple(pts[-1]*[s,1,1])
            for side,s in SIDES.items() for name,pts in zip(DIGITS,_rest(s))}


def bends():
    """Eight optional PIP supports, parented to the corresponding proximal bone."""
    for side,sign in SIDES.items():
        for name,p in zip(DIGITS[:4],_rest(sign)):
            root,mid,_=_names(side,name)
            axis=unit(p[2]-p[0])
            yield ('bend_'+side+'_'+name,root,tuple(p[1]*[sign,1.,1.]),
                   tuple((p[1]+axis*12.)*[sign,1.,1.]))


def bend_turns(q):
    """Half of the next joint's local rotation in world-aligned rest axes."""
    from scipy.spatial.transform import Rotation
    out={}
    for label,parent,_,_ in bends():
        child=parent[:-1]+'2'
        if child in q:
            v=Rotation.from_matrix(q[child]).as_rotvec()
            out[label]=Rotation.from_rotvec(.5*v).as_matrix()
    return out


def bend_weights(parts):
    """Give the extensor hood support through flexion while the palm side folds.

    A helper receives equal fractions from either side of its pivot. This
    preserves the original first-order motion and leaves the wrist unchanged.
    """
    for part in parts:
        if part.key not in ('hand_left_skin','hand_right_skin'):
            continue
        side=part.key.split('_')[1]
        sign=SIDES[side]
        w=part.weights
        count=sum((wt>0.).astype(int) for wt in w.values())
        for k,(digit,p) in enumerate(zip(DIGITS[:4],_rest(sign))):
            name='bend_'+side+'_'+digit
            root,mid,_=_names(side,digit)
            if name in w or root not in w or mid not in w:
                continue
            a,b=w[root],w[mid]
            ids=np.flatnonzero((count<4)&(a>0.)&(b>0.))
            if not len(ids):
                continue
            total=a[ids]+b[ids]
            t=(a[ids]-b[ids])/total
            up=_frame(p,k,1.)[3]
            height=(part.vertices[ids]*[sign,1.,1.]-p[1])@up
            # Round the maximum to keep the outer arc smooth at 50/50.
            strength=.20+.70*_smooth((height+11.)/15.)
            wt=strength*total*(1.-np.sqrt((t*t+.0121)/1.0121))
            offset=np.zeros(len(a),float)
            offset[ids]=np.maximum(0.,wt)
            w[root]=a-.5*offset
            w[mid]=b-.5*offset
            w[name]=offset
            count+=offset>0.


def curl(close,side):
    """XYZW rotations in unrotated bind axes. 0 is spread, 1 is closed.

    Fingers converge before they flex into the palm. A small early inward
    thumb turn tightens the relaxed pose. The full opposition arrives last.
    """
    from scipy.spatial.transform import Rotation
    sign=SIDES[side]
    target_angles=((74,173,242),(79,181,251),(83,185,253),(87,186,249))
    if not 0.<=close<=1.:
        raise ValueError("Use a closing weight between zero and one")
    if close==0.:
        return {b:(0.,0.,0.,1.) for d in DIGITS for b in _names(side,d)}
    # Y components of each unit shaft vector, set independently of flexion.
    relaxed=np.array([[.035,.016,.012],[-.016,-.009,-.007],
                      [-.101,-.038,-.026],[-.194,-.082,-.083]])
    fist=np.array([[.077,.052,.05],[.023,.001,.006],[-.062,-.052,-.042],[-.168,-.076,-.073]])
    lateral=relaxed+(fist-relaxed)*_smooth((close-.33)/.58)
    flex=close*(.2+.8*close)
    gather=_smooth(close/.30)
    opposition=(flex+.365*gather*(1.-_smooth((close-.3)/.53)))**1.65
    rotations={}
    reflection=np.array([sign,1,1])
    for k,(name,pts) in enumerate(zip(DIGITS,_rest(sign))):
        if name=='thumb':
            final=_THUMB_FINAL
            t=opposition
        else:
            angles=np.deg2rad(target_angles[k])
            if sign<0:
                # The extra thickness on the right palm stops the distal
                # joints a little earlier, especially under the little finger.
                angles[1:]-=np.deg2rad((3.,2.,2.5,6.)[k])
            axes=unit(np.diff(pts,axis=0))
            start=np.arctan2(-axes[:,2],axes[:,0])
            pitch=start+flex*(angles-start)
            dy=axes[:,1]+gather*(lateral[k]-axes[:,1])
            radius=np.sqrt(1.-dy**2)
            final=np.column_stack((radius*np.cos(pitch),dy,-radius*np.sin(pitch)))
            t=1.
        r=Rotation.identity()
        for bone,old,new in zip(_names(side,name),np.diff(pts,axis=0),final):
            a=unit(old*reflection)
            b=r.inv().apply(unit(new*reflection))
            axis=np.cross(a,b)
            angle=np.arctan2(np.linalg.norm(axis),a@b)
            vec=angle*unit(axis)
            r=r*Rotation.from_rotvec(vec)
            rotations[bone]=tuple(Rotation.from_rotvec(t*vec).as_quat())
    return rotations


def _smooth(t):
    t=np.clip(t,0.,1.)
    return t*t*(3.-2.*t)


def _palm_weight(side,x):
    w=_smooth((x-700)/44)
    return {side+'_lower_arm':1.-w,side+'_hand':w}


def _finger_weight(side,name,coordinate):
    if name=='thumb' and coordinate>=2.25:
        # The thumb turns through opposition. Keep the cuticle and its nail
        # bed rigidly on the distal phalanx as the pulp comes under load.
        return {_names(side,name)[-1]:1.}
    digit=DIGITS.index(name)
    lengths=np.linalg.norm(np.diff(_REST[digit],axis=0),axis=1)
    scale=(1.015,1.045,.988,.877,1.24)[digit]
    joints=np.r_[0.,lengths.cumsum()]
    d=np.interp(coordinate,np.arange(4),joints)-joints[:-1]
    t=np.clip(d/(scale*np.array([35.5 if digit<4 else 24.,18.,10.5])),-1.,1.)
    w=.5+t*(.63-.13*t*t)
    return dict(zip((side+'_hand',*_names(side,name)),(1.-w[0],w[0]-w[1],w[1]-w[2],w[2])))


def _frame(pts,digit,t):
    """Cross-section aligned to a phalanx, with a short blend at a joint."""
    axis=unit(np.diff(pts,axis=0))
    j=np.clip(int(t),0,2)
    p=pts[j]+(pts[j+1]-pts[j])*(t-j)
    x=axis[0]
    for i in (1,2):
        x=x+(axis[i]-x)*_smooth((t-i+.27)/.48)
    x=unit(x)
    # Thumb nail turns towards the front of the standing figure.
    roll=np.deg2rad((-9.,-3.,5.,12.,-54.)[digit])
    y=unit(np.cross([0,np.sin(roll),np.cos(roll)],x))
    z=np.cross(x,y)
    return p,x,y,z


def _wrist_row(x,detail):
    # 24 control points. Offset the cage to account for the smoothing limit.
    a=np.arange(24)*np.pi/12
    return np.column_stack((np.full(24,x),-58-.17*(x-698)-(39.4-.05*(x-698))*np.cos(a),
                            1448-.02*(x-698)-(31.34-.025*(x-698))*np.sin(a)))


def _palm_row(x,detail):
    """24 landmarks around the palm. Point 0 is radial, 6 palmar, 18 dorsal."""
    if x<718:
        return _wrist_row(x,detail)
    i=np.arange(24)
    k=np.minimum(i,24-i)
    # Heel and hollow, thenar pad, ulnar bolster, extensor plane.
    heel_y=np.array([-115,-108,-98,-91,-82,-73,-63,-53,-42,-31,-24,-21,-19])
    heel_z=np.array([1436,1421,1411,1404,1405,1416,1423,1422,1418,1415,1418,1427,1439,
                     1450,1458,1464,1468,1470,1471,1471,1470,1469,1465,1456])
    heel_y=heel_y[k].astype(float)
    heel_y[20:]=[-86,-95,-103,-110]
    head_y=np.array([-125,-123,-120,-111,-98,-84,-70,-57,-44,-33,-25,-21,-20])
    head_z=np.array([1437,1425,1417,1413,1417,1414,1417,1411,1413,1409,1412,1419,1426,
                     1434,1441,1449,1451,1456,1455,1463,1459,1462,1456,1449])
    # Advance the centre and step the little finger root back from its neighbours.
    offset=np.array([-1,-1,0,1,3,5,3,-1,-6,-10,-13,-14,-14])
    distal=_smooth((x-758)/61)
    z=heel_z+distal*(head_z-heel_z)
    y=heel_y+distal*(head_y[k]-heel_y)
    # Base of the metacarpal fans across the heel and into the first web.
    y[2] += 5.*_smooth((x-735)/29)*(1.-_smooth((x-766)/43))
    y[0:2] += 4.*np.exp(-((x-787)/14.)**2)
    y[23] += 4.*np.exp(-((x-770)/24.)**2)
    z[1:4] -= 4.*np.exp(-((x-771)/30.)**2)
    row=np.column_stack((x+distal*offset[k],y,z))
    w=_smooth((x-714)/39)
    return _wrist_row(x,detail)*(1-w)+row*w


def _webs(cage,side,rows):
    # Each trough rises from the palmar crease to the back of the hand,
    # leaving longer free fingers on the dorsal surface than on the palm.
    # The three interior troughs share vertices across adjacent fingers.
    border = [
        [(843,-121,1426),(843,-124,1433),(842,-125,1440),(842,-124,1447),(841,-121,1452)],
        [(846,-100,1421),(843,-101,1426),(840,-102,1434),(837,-102,1441),(835,-101,1450)],
        [(844,-71,1418),(842,-72,1424),(840,-72,1431),(837,-72,1438),(835,-72,1446)],
        [(830,-43,1413),(828,-43,1419),(826,-43,1425),(824,-43,1432),(823,-43,1440)],
        [(825,-25,1413),(825,-22,1417),(825,-21,1423),(825,-22,1430),(825,-25,1436)],
    ]
    volar=[(848,-115,1422),(851,-86,1418),(844,-57,1414),(829,-31,1410)]
    dorsal=[(839,-114,1457),(841,-85,1457),(836,-57,1451),(825,-32,1441)]
    roots=[]
    for k,edge in enumerate(border):
        if k in (0,4):
            name=DIGITS[0 if k==0 else 3]
            w=_finger_weight(side,name,.29)
        else:
            w={side+'_hand':.22,_names(side,DIGITS[k-1])[0]:.39,_names(side,DIGITS[k])[0]:.39}
        roots.append([cage.put(xyz,w) for xyz in edge])
    sockets=[]
    for k,name in enumerate(DIGITS[:4]):
        a,b=roots[k:k+2]
        upper=cage.put(dorsal[k],_finger_weight(side,name,.21))
        lower=cage.put(volar[k],_finger_weight(side,name,.39))
        sockets.append([a[2],a[1],a[0],lower,*b,upper,a[4],a[3]])
    outside=(sockets[0][0:2]+[v for s in sockets for v in s[2:4]]
             +sockets[-1][4:8]+[v for s in sockets[::-1] for v in s[8:10]]
             +sockets[0][10:12])
    cage.strip(rows[-1],outside,0)
    return sockets


def _palm(cage,side,detail):
    rows=[]
    for j,x in enumerate((704,715,729,746,765,787,804,820)):
        row=[]
        for i,p in enumerate(_palm_row(x,detail)):
            w=_palm_weight(side,p[0])
            if 2<=j<=5 and i in (23,0,1,2,3):
                # Opposition fades across the base of the first metacarpal.
                a=(0.,0.,.12,.48,.62,.19)[j]*{23:.50,0:1,1:1,2:.82,3:.4}[i]
                w[_names(side,'thumb')[0]]=a
                w[side+'_hand']-=a
            if j>=6:
                # Carry a fraction of MCP motion back over the metacarpals.
                # Between two knuckles, blend both motions into the same web.
                lane=np.clip((min(i,24-i)-3)*.5,0.,3.)
                for k in sorted({int(np.floor(lane)),int(np.ceil(lane))}):
                    scale=(1.015,1.045,.988,.877)[k]
                    t=np.clip((p[0]-_REST[k,0,0])/(35.5*scale),-1.,1.)
                    a=(.5+t*(.63-.13*t*t))*(1.-abs(k-lane))
                    w[_names(side,DIGITS[k])[0]]=a
                    w[side+'_hand']-=a
            row.append(cage.put(p,w))
        if j:
            cage.strip(rows[-1],row,0,skip=(23,0,1) if 3<=j<=5 else ())
        rows.append(row)
    sockets=_webs(cage,side,rows)
    # Walk the boundary of the opening in the radial side of the hand.
    thumb=([rows[j][2] for j in (2,3,4,5)]+[rows[5][i] for i in (1,0,23)]
           +[rows[j][23] for j in (4,3,2)]+[rows[2][i] for i in (0,1)])
    return rows[0],sockets+[thumb]


def _profile(t,digit):
    """Width, palmar depth and dorsal depth of the phalanx at station t."""
    # Keep the soft finger pads full between the flatter flexion furrows.
    stations=[.45,.70,.88,1.,1.14,1.30,1.58,1.80,1.96,2.,2.18,2.31,2.54,2.76,2.89,2.99]
    profiles=np.array([
        [12.2,11.6,11.6,11.9,11.7,10.9,10.5,10.3,10.4,10.5,10.3,10.0,9.8,9.5,8.4,5.4],
        [14.3,13.3,12.1,11.4,11.7,11.9,11.6,10.8,10.1,10.0,10.6,11.1,11.5,10.4,8.4,5.3],
        [12.6,11.6,11.8,12.3,11.8,10.6, 9.8, 9.6,10.3,10.2, 9.4, 8.7, 8.3, 7.8,6.7,4.3],
    ])
    scale=(1.015,1.045,.988,.877,1.24)[digit]
    return np.array([np.interp(t,stations,row) for row in profiles])*scale


def _ring(cage,side,pts,digit,t):
    p,x,y,z=_frame(pts,digit,t)
    w,lower,upper=_profile(t,digit)
    if digit==4 and t<1.:
        w,lower,upper=17.2,17.8,16.9
    phi=np.arange(12)*np.pi/6.
    u=-np.cos(phi)
    v=-np.sin(phi)
    # Wider nail corners and a flatter dorsal surface over the distal phalanx.
    bed=_smooth((t-2.)/.23)
    u[7:12]+=bed*np.array([.079,.263,0.,-.263,-.079])
    v[7:12]+=bed*np.array([-.092,-.118,0.,-.118,-.092])
    along=np.zeros(12)
    if 2.15<t<2.45:
        along[8:11]=[1.5,-1.2,1.45]
    if 2.78<t<2.97:
        along[8:11]=[-.6,1.7,-.45]
    z0=v*np.where(v>0,upper,lower)
    z0-=1.2*_smooth((t-2.55)/.48)
    xyz=p+along[:,None]*x+(u*w)[:,None]*y+z0[:,None]*z
    weights=_finger_weight(side,DIGITS[digit],t)
    return [cage.put(q,weights) for q in xyz]


def _nail(cage,side,pts,digit,detail,root,mid,end):
    """Cuticle, lateral folds, free edge and nail in a single sewn surface."""
    region=3+2*digit
    perimeter=[root[8],root[9],root[10],mid[10],end[10],end[9],end[8],mid[8]]
    p,x,y,z=_frame(pts,digit,2.56)
    outer=np.array([cage.verts[v][:3] for v in perimeter])
    weights=_finger_weight(side,DIGITS[digit],2.75)
    # Distal edge has no cuticle. Keep the lower ridge under its free lip.
    lift=np.array([1.,1.,1.,1.,.12,-.25,.12,1.])
    crown=np.array([.42,0.,.42,.45,.45,0.,.45,.45])
    layers = ((.967,.67),(.896,-.41),(.823,.12)) if detail in ('study','master','game') else ()
    for scale,h in layers:
        delta=outer-p
        planar=delta-np.outer(delta@z,z)
        xyz=outer-(1.-scale)*planar+np.outer(h*lift+crown*(1-scale)*3,z)
        ids=[cage.put(q,weights) for q in xyz]
        for i,v in enumerate(perimeter):
            j=(i+1)%8
            cage.quad(v,perimeter[j],ids[j],ids[i],region)
        perimeter=ids
    top=np.array(cage.verts[mid[9]][:3])
    centre=cage.put(top+z*.23,weights)
    for i in range(0,8,2):
        cage.quad(perimeter[i],perimeter[i+1],centre,perimeter[(i-1)%8],region,digit+1)


def _digit(cage,side,pts,digit,socket,detail):
    region=2+digit*2
    small=detail=='far'
    if small:
        stations = [.57,1.,1.5,2.,2.29,2.59,2.91]
    else:
        stations=[.54,.77,.94,1.035,1.18,1.48,1.79,1.96,2.08,2.27,2.56,2.89,2.972]
    if digit==4:
        stations=([.86,1.17]+stations[2:]) if small else ([.81,.965,1.13]+stations[5:])
    elif digit in (2,3):
        stations[0]=(.60,.64)[digit-2]
    if detail=='mid':
        stations=[t for t in stations if t not in (.77,1.79,2.972)]
    prev=socket
    bed=[]
    for t in stations:
        ring=_ring(cage,side,pts,digit,t)
        cut=2.45<t<2.96
        if prev is socket and digit<4:
            # Round the interdigital saddle before it opens into two shafts.
            # Extra support along the back and palm keeps the web from
            # collapsing to a knife edge after flexion.
            support=[]
            for i,(a,b) in enumerate(zip(prev,ring)):
                sidewall=(i in (11,0,1) and digit>0) or (i in (5,6,7) and digit<3)
                d=np.array(cage.verts[b])-cage.verts[a]
                v=np.array(cage.verts[a])+d*(.24 if sidewall else .51)
                if sidewall:
                    v[1]+=(2.3 if i in (0,6) else 1.55)*(1 if i in (11,0,1) else -1)
                support.append(cage.put(v[:3],dict(zip(cage.bones,v[3:]))))
            cage.strip(prev,support,region)
            prev=support
        cage.strip(prev,ring,region,skip=(8,9) if cut else ())
        if 2.15<t<2.96:
            bed.append(ring)
        prev=ring
    _nail(cage,side,pts,digit,detail,*bed)
    p,x,y,z=_frame(pts,digit,3.)
    center=cage.put(p+x*1.2-z*1.9,_finger_weight(side,DIGITS[digit],3.))
    for i in range(0,12,2):
        cage.quad(prev[i],prev[i+1],prev[(i+2)%12],center,region+(i>=6))


def _build(side,sign,detail,*,carrier=False):
    bones=[side+'_lower_arm',side+'_hand']+[b for d in DIGITS for b in _names(side,d)]
    cage=Cage(bones)
    wrist,sockets=_palm(cage,side,detail)
    palm_end=len(cage.quads)-24
    rest=_rest(sign)
    for k,socket in enumerate(sockets):
        if k==4:
            thumb_begin=len(cage.quads)
        _digit(cage,side,rest[k],k,socket,detail)
    if carrier:
        # Retain the last full knuckle loop, stopping before the webs. The
        # thumb cuff ends over the base of its first phalanx.
        thumb_end=thumb_begin+12*(2 if detail=='far' else 3)
        for i,(region,_) in enumerate(cage.tags):
            cage.tags[i]=(region,int(i<palm_end or thumb_begin<=i<thumb_end))
    steps={'far':0,'mid':1,'game':1,'study':2,'master':3}[detail]
    p,f,labels,rim=cage.subdivide(steps,wrist)
    if detail=='far':
        # Project the cage once so the outside of a flexed knuckle retains
        # the same clearance as the subdivided meshes.
        p=cage.subdivide(1,wrist)[0][:len(p)]
    # Restore the shape of the common analytic surface across the wrist.
    a=np.arange(len(rim))*2*np.pi/len(rim)
    p[rim,:3]=np.column_stack((np.full(len(a),704),-59.02-38.7*np.cos(a),1447.88-30.85*np.sin(a)))
    start=seam('wrist',detail,1)
    skin=np.zeros((len(start),p.shape[1]))
    skin[:,:3]=start
    skin[:,3]=1.
    boundary=np.arange(len(p),len(p)+len(start))
    bridge,tags=stitch(boundary,rim)
    if detail=='mid':
        # Retain the refined face centres while skipping the new edge points.
        # The wrist and the individual finger contours keep their ordered rims.
        p0,f0,_,rim0=cage.subdivide(0,wrist)
        centre=np.broadcast_to(np.arange(len(f0))[:,None]+len(p0),f0.shape)
        tri=np.stack((f0,np.roll(f0,-1,1),centre),axis=2).reshape(-1,3)
        p=np.vstack((p[:len(p0)],.76*p[f0].mean(axis=1)+.24*p[-len(f0):]))
        boundary=np.arange(len(p),len(p)+len(start))
        bridge,tags=stitch(boundary,rim0)
    else:
        tri=triangles(p,f)
        labels=np.repeat(labels,2,axis=0)
    tri=np.vstack((tri,bridge))
    if carrier:
        tags[:,1]=1
    labels=np.vstack((labels,tags))
    p=np.vstack((p,skin))
    regions=np.where(labels[:,0]==12,0,labels[:,0])
    if carrier:
        labels[:,0]=regions
    xyz=sculpt(p[:,:3].copy(),tri,regions,rest,detail,sign,_frame,normals)
    weights=np.clip(p[:,3:],0.,1.)
    # During full opposition the web folds toward the palm. Keep the inside
    # of that saddle on the hand to avoid a pinch where the thumb turns.
    x,y,z=xyz.T
    saddle=np.exp(-((x-781.)/17.)**2-((y+117.)/13.)**2-((z-1410.)/23.)**2)
    if detail=='mid':
        saddle*=1.27
    for joint,share in ((-3,.21),(-2,.39)):
        delta=share*saddle*weights[:,joint]
        weights[:,joint]-=delta
        weights[:,1]+=delta
    weights[weights<1.e-9]=0.
    # Only a few vertices beside a web inherit a fifth influence, under 1%.
    spill=np.flatnonzero((weights>0).sum(axis=1)>4)
    if len(spill):
        drop=np.argsort(weights[spill],axis=1,kind='stable')[:,:-4]
        weights[spill[:,None],drop]=0.
    weights/=weights.sum(axis=1,keepdims=True)
    return xyz,tri,labels,weights,bones,boundary


def _parts(side,sign,detail):
    xyz,tri,labels,weights,bones,boundary=_build(side,sign,detail)
    xyz[:,0]*=sign
    if sign==-1:
        tri=tri[:,::-1].copy()
    n=normals(xyz,tri)
    # Use the exact derivative of frame.seam at the join.
    a=np.arange(len(boundary))*2*np.pi/len(boundary)
    tangent=np.column_stack((a*0.,39*np.sin(a),-31*np.cos(a)))
    slope=seam('wrist',detail,sign,1.)-seam('wrist',detail,sign)
    n[boundary]=unit(sign*np.cross(tangent,slope))
    chunks={i:[] for i in range(6)}
    for region in range(13):
        ids=labels[:,0]==region
        vertices,f=np.unique(tri[ids],return_inverse=True)
        if region in (0,1,12):
            uv=palm_chart(xyz[vertices]*[sign,1.,1.],f[:,::sign],region)
        else:
            # Stable, different locations for each digit's two skin patches.
            uv=chart(xyz[vertices]*[sign,1.,1.],f[:,::sign],region,physical=True,relax=True)
            uv=(uv+np.array([region*37.73+23.*sign,region*11.47]))/128.
        materials=labels[ids,1]
        for mat in np.unique(materials):
            idx,local=np.unique(f[materials==mat],return_inverse=True)
            chunks[mat].append((vertices[idx],local,uv[idx]))
    parts=[]
    for mat,groups in chunks.items():
        ii,ff,uu=[],[],[]
        offset=0
        for vertices,f,uv in groups:
            ii.append(vertices)
            ff.append(f+offset)
            uu.append(uv)
            offset+=len(vertices)
        used=np.concatenate(ii)
        key='hand_'+side+('_skin' if mat==0 else '_'+DIGITS[mat-1]+'_nail')
        w={name:weights[used,i].copy() for i,name in enumerate(bones) if weights[used,i].max()>0.}
        colors=tint(xyz[used],n[used],_rest(sign),sign,_frame,mat)
        if mat:
            # Orient the finer nail ridges along the axis of growth.
            base,dx,dy,_=_frame(_rest(sign)[mat-1],mat-1,2.56)
            p=xyz[used]*[sign,1.,1.]-base
            uv=np.column_stack((-p@dy,p@dx))/16.+[.45+.17*mat,.62+.13*sign]
        else:
            uv=np.vstack(uu)
        parts.append(Part(key,side+'_hand','skin' if mat==0 else 'nail',xyz[used],np.vstack(ff),
                          uv=uv,normals=n[used],colors=colors,weights=w))
    return parts


def anatomy(detail='game'):
    if detail not in DETAIL:
        raise ValueError(detail)
    return [part for side,sign in SIDES.items() for part in _parts(side,sign,detail)]


def costume(detail='game'):
    from hands_bracer import bracer
    return bracer(detail,_build)
