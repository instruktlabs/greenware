"""Costume fit over the pectoral shelf and upper back. All layers share one continuous space."""
import numpy as np
from torso import g,ease

def girdle(v):
    """Roll the acromion into the lateral deltoid. Carry all the carrier panels with the chest."""
    x,y,z=v.T
    a=abs(x)
    # The midpoint of the upper arm is below the outer end of the clavicle.
    # A shallow saddle with a rise over the cap, falling away along the arm.
    rise=ease((z-1452.)/108.)*ease((a-109.)/58.)*ease((388.-a)/75.)
    roof=8.8*g(a,228.,48.)-6.2*g(a,176.,34.)-13.1*g(a,276.,64.)
    dz=rise*roof*g(y,-15.,112.)
    dz-=rise*5.4*g(a,185.,21.)*g(y,-79.,53.)
    # The deltopectoral interval runs down and out from under the strap,
    # turning into the fold along the front of the armpit.
    support=ease((z-1310.)/53.)*ease((1601.-z)/55.)*ease((389.-a)/84.)
    front=ease((-y-24.)/78.)
    outside=213.-.41*(z-1493.)+.00103*(z-1493.)**2
    crease=g(a,outside,22.4)*g(z,1505.,67.)
    lower=1399.+.22*(a-184.)+.0023*(a-160.)**2
    shell=6.8*g(a,112.,75.)*g(z,1443.+.20*(a-109.),73.)
    shell+=5.2*(g(x,74.,61.)+g(x,-74.,61.))*g(z,1462.,71.)
    shell-=3.4*g(x,0.,23.)*g(z,1439.,76.)
    shell+=3.6*g(a,144.,62.)*g(z,lower+6.,38.)
    head=16.2*g(a,outside+39.,40.)*g(z,1508.,58.)
    head+=9.1*g(a,270.,37.)*g(z,1452.,51.)
    tail=g(a,311.-.22*(z-1460.),21.)*g(z,1482.,50.)
    dy=front*support*(12.65*crease-shell-head+4.15*tail)
    # Ease the clavicular plane into a rounded, oblique leading edge.
    dy+=support*front*(5.6*g(a,192.,24.)-5.8*g(a,240.,32.))*g(z,1541.,41.)
    # The rear head drapes from the scapular spine toward the insertion,
    # ending above the two triceps heads in a softly slanted, shallow recess.
    rear=ease((y+14.)/72.)
    end=302.+.24*(z-1478.)
    back=10.4*g(a,225.,62.)*g(z,1483.-.43*(a-210.),66.)
    back+=5.6*g(a,259.,49.)*g(z,1486.,59.)
    back-=4.3*g(a,end,22.)*g(z,1464.,61.)
    back-=8.6*g(a,187.+.28*(z-1475.),25.)*g(z,1472.,58.)
    dy+=rear*support*back
    # Bend the anterior and posterior heads down into a common tendon.
    forward=g(y,-100.,75.)
    dz-=ease((a-120.)/60.)*ease((395.-a)/42.)*8.3*g(a,267.,53.)*g(z,1452.,78.)*(forward+g(y,60.,68.))
    dz+=ease((a-130.)/39.)*ease((395.-a)/40.)*8.6*g(a,302.,48.)*g(z,1527.,61.)*g(y,-12.,91.)
    # The upper fibres drape across the head of the humerus. Restore a broad
    # radius at the insertion where shoulder and long biceps contours cross.
    span=g(a,304.,39.)*ease((z-1446.)/62.)
    dz+=6.3*span*g(y,-56.,74.)
    dy-=4.05*span*g(y,-70.,62.)
    return np.stack((x,y+dy,z+dz),axis=-1)

def shape(v):
    x,y,z=v.T
    a=np.abs(x)
    # The front plate rides on the upper chest. Its sternum channel is
    # shallower than the cleft between the underlying pectorals.
    high=ease((z-1210)/91)*ease((1604.-z)/66.)
    influence=high*ease((292-a)/94)
    peclevel=1407+.16*(a-65)+2.4*np.tanh(x/42)
    shelf=12.6*g(z,peclevel+17,101)*(.58+.42*g(a,108,91))
    shelf+=3.7*g(z,peclevel-13,55)*g(a,96,80)
    shelf-=2.4*g(z,peclevel-69,24)*g(a,79,112)
    shelf-=5.7*g(z,peclevel+2,81)*g(x,1,31)
    shelf+=5.3*g(z,1502+.19*a,32)*g(a,75,108)
    # The round inner corner rolls toward the sternum. The lower edge
    # climbs toward the tendon behind the front of the upper arm.
    # Keep all carrier layers on the same continuous support.
    ledge=1354.+.00188*(a-60.)**2+2.6*np.tanh(x/38.)
    upper=14.7*g(z,1494+.107*a,82.)+3.8*g(z,1456.+.08*a,51.)
    upper+=4.3*g(z,ledge+43.,39.)-2.2*g(z,ledge-8.,24.)
    upper-=4.6*g(a,166.,51.)*g(z,1375.,45.)
    upper+=3.6*(g(x,78.,61.)+g(x,-78.,61.))*g(z,1442.+.23*(a-78.),67.)
    density=ease((260.-a)/89.)*(1.-.098*g(x,0.,27.)*g(z,1444.,64.))
    shelf+=upper*density
    shelf-=3.8*g(x,-.8,22.)*g(z,1438.,53.)
    shelf+=5.0*g(x,0.,34.)*g(z,1523.,41.)
    shelf-=4.7*g(a,166-.30*(z-1450),14.)*g(z,1477.,46.)
    back=10*g(z,1405+.28*a,119)*g(a,101,90)
    delta=(-shelf*ease((-y-49)/73)+back*ease((y+13)/63))*influence
    flank=(11.*g(z,1410,115)+4.6*g(z,1460,94)-4.3*g(z,1282,61))*influence
    widen=np.tanh(x/106.)*flank
    # A braced abdomen projects under the carrier. Leave the lower buckle and
    # waistband in their own space. The same smooth envelope carries the cloth.
    core = ease((z-1103.)/95.)*ease((1402.-z)/104.)
    brace = 12.8*g(x,0.,136.)+6.5*(g(x,66.,59.)+g(x,-66.,59.))
    delta -= core*brace*ease((-y-50.)/87.)
    widen += core*7.7*np.tanh(x/68.)*g(y,-39.,149.)
    # Sternomastoid heads fan out onto the clavicles. Broader upper
    # trapezius and nuchal crests rise behind, with a shared smooth
    # tangent at the neck join. They also lift the shoulder webbing.
    neck=ease((z-1489)/39)*ease((1604-z)/37)
    front=ease((-y-45)/55)
    rear=ease((y+41)/60)
    sternum=(z-1499)*.485+12
    scm=7.8*g(a,sternum,14.)*g(z,1566,58.)
    scm+=3.1*g(a,sternum+19,13.)*g(z,1552,32.)
    scm-=2.4*g(a,sternum-20,11.)*g(z,1552,46.)
    scm+=4.8*g(a,0,14.)*g(z,1576,15.)
    scm+=2.9*g(a,86,63.)*g(z,1524+.2*a,10.5)
    delta-=neck*scm*front*ease((y+174.)/42.)
    # Hold the upper end of the neck. Rise is stronger on the rear plane.
    rise=ease((a-80.)/31)*g(a,104,52)*g(y,-3,99.)*ease((z-1478)/99)
    tilt=7.7*rise
    return girdle(nape(np.stack((x+widen,y+delta,z+tilt),axis=-1)))

def nape(v):
    """Carry the upper trapezius from the shoulder spine into the nape."""
    x,y,z=v.T
    def pair(c,w):
        return g(x,c,w)+g(x,-c,w)
    # Sum the two bellies continuously across the midline. A narrow
    # channel remains as the posterior crests converge near the occiput.
    envelope=ease((z-1430.)/123.)*ease((1682.-z)/95.)
    along=36.+.29*(1604.-z)+.95*np.tanh(x/23.)
    bulk=12.4*pair(along,35.)+4.7*pair(82.+.48*(1566.-z),49.)
    bulk+=6.4*g(x,0.,42.)*g(z,1553.,39.)
    channel=4.45*g(x,.82,15.3)*g(z,1620.,43.)
    # Two shallow ridges beside C7 converge slowly toward the skull.
    ridge=25.5+.134*(1614.-z)+1.1*np.tanh(x/18.)
    crest=4.15*pair(ridge,18.7)*g(z,1625.,48.)*ease((1679.-z)/33.)
    bulge=ease((y+69.)/89.)*(envelope*(bulk-channel)+crest)
    # The outer slope of the neck must run down to the shoulder without
    # a step over C7. Bias the lift toward the back of the clavicle and
    # bring it to zero under the jaw and the rigid occipital pad.
    open_back=ease((y+117.)/78.)*ease((1678.-z)/64.)
    flank=ease((z-1489.)/39.)*ease((1622.-z)/47.)
    expand=6.3*flank*np.tanh(x/35.)*ease((abs(x)-33.)/40.)*g(abs(x),79.,48.)
    expand+=12.4*open_back*g(z,1573.,60.)*(g(x,78.,44.)-g(x,-78.,44.))
    # The mastoid and the neck root are separated by a broad lateral hollow.
    lateral=g(y,-33.,55.)*(g(x,79.,37.)-g(x,-79.,37.))
    expand+=lateral*ease((1677.-z)/42.)*(1.9*g(z,1652.,18.)-2.8*g(z,1621.,17.))
    slope=g(z,1577.,99.)*ease((z-1416.)/104.)*ease((1677.-z)/86.)
    tilt=29.8*slope*g(y,-13.,79.)*pair(72.,51.)*ease((y+134.)/63.)
    # Broad paired descents at the nape turn out to the shoulder spine.
    # Keep the scar at the surface without drawing a second vertical line.
    fan=ease((z-1460.)/123.)*ease((1678.-z)/58.)*ease((y+28.)/88.)
    offset=34.+23.*ease((1646.-z)/64.)+33.*ease((1585.-z)/73.)
    bulge+=fan*(10.3*pair(offset,32.)+4.2*pair(offset+32.,30.)-4.5*g(x,0.,26.))
    tilt+=7.3*open_back*pair(94.,39.)*g(z,1575.,55.)*g(y,22.,71.)
    # Carry the lower taper of the healed scar over the shared neck loop.
    # The upper relief is already in the anatomical portrait.
    if np.any((abs(x)<22.) & (y>0.) & (z>1570.) & (z<1622.)):
        from portrait_planes import scar_field
        bulge+=scar_field(x+expand,y+bulge,z+tilt)[1]*ease((1622.-z)/15.)
    return np.stack((x+expand,y+bulge,z+tilt),axis=-1)

def compress(v):
    """Set the padded shoulder saddle down against the upper trapezius."""
    x,y,z=v.T
    a=abs(x)
    pad=ease((a-99.)/35.)*ease((165.-a)/34.)*ease((z-1492.)/65.)
    dome=g(y,-5.,150.)*ease((y+165.)/66.)*ease((111.-y)/57.)
    rear=ease((y-5.)/60.)*ease((126.-y)/44.)
    cut=(4.2*dome+10.7*rear+8.*g(y,-89.,32.))*pad
    cut+=(5.6*g(y,4.,42.)-3.6*g(y,-62.,33.))*g(a,158.,31.)*ease((z-1499.)/78.)
    return np.stack((x,y,z-cut),axis=-1)


def breast(v):
    """Shape the two medial heads, notch and clavicle ends inside the carrier V."""
    w=shape(v)
    x,y,z=w.T
    a=abs(x)
    active=ease((-y-76.)/48.)*ease((z-1353.)/72.)*ease((1565.-z)/48.)
    # Ease into the upper chest from the collar, letting the center
    # deepen gradually where the muscle's lower fibres meet.
    seam=1.3*np.tanh((z-1492.)/35.)+.62
    width=16.5+10.8*ease((z-1460.)/46.)
    hollow=(6.0*g(z,1438.,56.)+7.8*g(z,1477.,30.)+1.8*g(z,1518.,24.))*g(x,seam,width)
    ledge=5.8*g(z,1469.+.11*a,41.)*g(a,28.,27.)
    notch=1.45*g(x,-.7,20.8)*g(z,1525.+.31*a,13.)
    heads=1.8*g(z,1517.+.21*a,15.5)*g(a,38.,34.)
    w[:,1]+=active*(hollow+notch-ledge-heads)
    return w

def focus(v):
    """Tension inside the brow moves skin and rooted hair together in skull space."""
    x,y,z=v.T
    a=abs(x)
    mask=ease((-y-109.)/31.)*ease((z-1760.1)/11.65)*ease((1797.-z)/18.)
    pad=g(a,23.+.19*(z-1767.),14.)*g(z,1768.,12.8)
    wing=g(a,44.,13.)*g(z,1772.,9.)
    dz=(-1.83*pad+.82*wing)*mask
    dy=-(2.43*pad+.44*wing)*mask
    dx=-.83*pad*np.tanh(x/9.)*mask
    return np.stack((x+dx,y+dy,z+dz),axis=-1)


def fitted(parts):
    for part in parts:
        if part.key=='face_skin':warp=lambda v:focus(nape(v))
        elif part.key.endswith(('_brow','_lash')):warp=focus
        elif part.key=='torso_upper':warp=breast
        elif part.key.startswith(('vest_','harness_')):warp=lambda v:compress(shape(v))
        else:continue
        v=part.vertices
        if part.normals is not None:
            # Use the inverse transpose of the same warp at this vertex.
            basis=np.eye(3)*.02
            grad=np.stack([(warp(v+b)-warp(v-b))/.04 for b in basis],axis=1)
            n=np.linalg.solve(grad,part.normals[...,None])[...,0]
            part.normals=n/np.linalg.norm(n,axis=1,keepdims=True)
        part.vertices=warp(v)
        if part.key.startswith(("vest_","harness_")) and part.normals is not None:
            # Read the final cut rather than the ideal continuous pattern. A bend
            # over a convex edge changes the fitted triangle tangent.
            from vest_tools import normals
            for start,center in getattr(part,'cap_fans',()):
                part.vertices[center]=np.mean(part.vertices[start:center],axis=0)
            n=normals(part.vertices,part.faces)
            # A very fine transverse stitch needs a continuously transported
            # round section. Preserve its local analytic normal on small tips.
            if 'thread' in part.key:
                from vest_tools import unit
                q=part.vertices[part.faces]
                faces=unit(np.cross(q[:,1]-q[:,0],q[:,2]-q[:,0]))
                def margin(ns):
                    score=(ns[part.faces]*faces[:,None,:]).sum(axis=2)
                    result=np.ones(len(ns))
                    np.minimum.at(result,part.faces,score)
                    return result
                n=np.where((margin(n)>margin(part.normals))[:,None],n,part.normals)
            part.normals=n
    return parts
