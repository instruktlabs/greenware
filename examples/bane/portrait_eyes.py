"""Socket and corneal sections. Lid margins turn back onto each globe."""
import numpy as np
from scipy.interpolate import PchipInterpolator
from scipy.spatial import cKDTree
from frame import JOINTS
from portrait_planes import g, ramp, skull, x_to_u, brow_line
from portrait_topology import angles, bands, normals
from surface import Part


RX, RY, RZ = 16.1, 10.65, 14.65
IRIS = 6.21
PUPIL = 2.47
GAZE = 1.13


def _axis(s):
    return GAZE+.082*s,-.22+.09*s


def depth(dx,dz,s):
    """Front of the tear film in each orbit's lateral and vertical frame.

    Add curvature through the optical zone and integrate a decreasing
    slope beyond it to meet the white of the eye with two derivatives.
    Centre the vertex normal on the pupil so both eyes look ahead.
    """
    ax,az = _axis(s)
    slope = .102
    x = dx-ax*(1.+RY/(slope*RX**2))
    z = dz-az*(1.+RY/(slope*RZ**2))
    inner,outer = 4.83**2,6.83**2
    t = (x*x+z*z-inner)/(outer-inner)
    u = np.clip(t,0.,1.)
    lift = .5*slope*(outer-inner)*(.5-u+u**3-.5*u**4-np.minimum(t,0.))
    return RY*np.sqrt(np.maximum(0.,1.-(dx/RX)**2-(dz/RZ)**2))+lift


def globe(name,s,size):
    # A single surface with contiguous material zones. Both sides of each
    # material cut inherit identical positions and surface normals.
    origin = np.array(JOINTS[name+"_eye"])
    n = size.ball
    t = angles(n)[None,:]
    c,b = np.cos(t),np.sin(t)
    k = size.rings
    radial = 1./np.sqrt((c/RX)**2+(b/RZ)**2)
    stop = np.arcsin(IRIS/radial)
    npupil,niris,nsclera = {4:(5,11,33),2:(3,6,20),1:(2,4,12),0:(1,3,8),-1:(1,2,5)}[k]
    pupil = np.linspace(0,PUPIL,npupil+1)[1:]
    iris = np.linspace(PUPIL,IRIS,niris+1)[1:]
    rr = np.r_[pupil,iris][:,None]
    f = np.linspace(0,1,nsclera+1)[1:-1,None]
    alpha = np.vstack((np.arcsin(rr/radial),stop+(np.pi-stop)*f))
    radius = np.sin(alpha)*radial
    y = -RY*np.cos(alpha)
    # Decentre the visible limbus slightly toward each temple while the
    # actual eyeball stays pivoted at its frame point.
    shift = ramp(alpha,1.39,.42)
    lateral,centre = _axis(s)
    qx = radius*c+s*lateral*shift
    qz = radius*b+centre*shift
    y = np.where(alpha<np.pi/2,-depth(s*qx,qz,s),y)
    v = np.stack((qx,y,qz),axis=-1)
    v = origin + np.vstack(([s*lateral,-depth(lateral,centre,s),centre],v.reshape(-1,3),[0,RY,0]))
    idx = np.arange(1,len(v)-1).reshape(-1,n)
    cap = np.stack((idx[0],np.roll(idx[0],-1),np.zeros(n,int)),axis=1)
    rear = np.stack((np.roll(idx[-1],-1),idx[-1],np.full(n,len(v)-1)),axis=1)
    faces = np.vstack((cap,bands(idx,True),rear))
    nn = normals(v,faces)
    # A material cut and a coarser ring of sclera must not shift the
    # reflection or pull the pupil out of focus. Sample the actual slope.
    front = (v[:,1]<origin[1]) & (np.linalg.norm(v[:,[0,2]]-origin[[0,2]],axis=1)<9.)
    x,z = (v[front]-origin)[:,[0,2]].T
    h = .003
    dx = (depth(s*(x-h),z,s)-depth(s*(x+h),z,s))/(2.*h)
    dz = (depth(s*x,z-h,s)-depth(s*x,z+h,s))/(2.*h)
    nn[front] = np.stack((dx,-np.ones_like(dx),dz),axis=1)/np.sqrt(1.+dx*dx+dz*dz)[:,None]
    uv = np.stack((c*alpha,b*alpha),axis=-1)/(2*np.pi)
    uv = .5+np.vstack(([0.,0.],uv.reshape(-1,2),[0.,0.]))
    cuts = [0,n*(2*npupil-1),n*(2*(npupil+niris)-1),len(faces)]
    out = []
    for j,material in enumerate(("pupil","iris","sclera")):
        ii,local = np.unique(faces[cuts[j]:cuts[j+1]],return_inverse=True)
        color = np.ones((len(ii),3))
        x,_,z = (v[ii]-origin).T
        if material == "iris":
            r = np.hypot(x-s*lateral,z-centre)
            # Banded limbus, inner amber ring and radial folds in the stroma.
            phase = np.arctan2(z,x)
            line = .08*np.sin(17*phase+s*.2) + .07*np.cos(11*phase+r*.31)
            color *= (.76 + line - .46*ramp(r,5.1,6.04) - .27*g(r-2.52,.29))[:,None]
            color[:,2] *= 1.-.39*g(r-3.3,.85)
        if material == "sclera":
            rim = np.abs(x)/RX
            color *= [.78,.75,.77]
            color[:,1] *= 1.-.29*rim**3
            color[:,2] *= 1.-.27*rim**3
        tri = local.reshape(-1,3)
        positions, normal = v[ii], nn[ii]
        coords = uv[ii].copy()
        if material=="sclera":
            # The back pole would cover the forward UV disk. Separate
            # only its final cap, with the exact seam normals retained.
            rim = np.arange(len(ii)-1-n,len(ii))
            tri[-n:] = tri[-n:]+n+1
            positions = np.vstack((positions,positions[rim]))
            normal = np.vstack((normal,normal[rim]))
            color = np.vstack((color,color[rim]))
            mapped = np.column_stack((c[0],-b[0]))*.058+[.072,.072]
            coords = np.vstack((coords,mapped,[.072,.072]))
            keep = np.arange(len(positions))!=len(ii)-1
            positions,normal,color,coords = [v0[keep] for v0 in (positions,normal,color,coords)]
            tri -= (tri>len(ii)-1)
        else:
            # Keep circular markings concentric with the displaced pupil.
            # Each iris has a different rotation within the same chart.
            ang = .72 if s>0 else -.85
            c0,b0 = np.cos(ang),np.sin(ang)
            circle = np.column_stack((x-s*lateral,z-centre))
            coords = .5+.485/IRIS*(circle @ np.array([[c0,b0],[-b0,c0]]))
        out.append(Part("face_"+name+"_"+material,"face",material,
                        positions,tri,coords,normal,color,bind="head"))
    return out


_RADII = {
    4: [ .94,.88,.82,.755,.70,.65,.615,.58,.55,.52,.49,.465,.44,.415,.39,
         .37,.35,.333,.315,.30,.28,.264,.25,.235,.22,.20,.18,.16,.14,.12,
         .105,.09,.073,.055,.039,.024,.012,0.],
    2: [ .89,.78,.67,.58,.51,.45,.40,.35,.315,.28,.25,.215,.175,.14,.105,.07,.04,.018,0.],
    1: [ .79,.60,.46,.36,.28,.21,.14,.08,.041,0.],
    0: [ .68,.44,.29,.17,.071,0.],
   -1: [ .53,.25,.075,0.],
}

_K = [0.,.03,.07,.14,.20,.25,.28,.33,.39,.47,.58,.70,.80,.90,1.]
_TOP = PchipInterpolator(_K,[.1,.76,1.36,1.51,.94,-.21,-.34,.79,1.87,1.92,1.04,.25,.05,.01,0.])
_LOW = PchipInterpolator(_K,[.1,.46,.96,1.36,1.11,.17,-.07,.42,1.18,1.51,1.03,.08,-.36,-.18,0.])


def margin(a,b,s):
    """Compressed upper lid, flatter lower sweep, lateral corner set lower."""
    sin = b*np.abs(b)**.41
    z = 1758.10 - .26*a - 1.64*a*a + .14*s
    z += np.where(b>0.,(2.74+1.08*a+.29*s),(4.58+.69*a-.41*s))*sin
    z += .11*g(a+.8,.17) - .23*g(a-.82,.21)
    # The tendon holds the tips of the canthi as the lid compresses.
    # Ease off the pressure where the two curves share their tangent.
    pull = np.maximum(0.,b)*ramp(b,0.,.104)
    z += pull*(.44*g(a-.11,.44)-.73*g(a+.66,.27)-.32*g(a-.59,.27))
    z -= pull*(.31+.62*g(a+.37,.33))
    z += np.maximum(0.,-b)*(.31*g(a+.39,.43)-.25*g(a-.37,.25))
    return 34.+14.82*a,z


def eyelid(skin,name,s):
    key = name+"_lid"
    pts,chart = skin.rim(key)
    angle = angles(len(pts))
    a,b = s*np.cos(angle),np.sin(angle)
    edge_x,edge_z = margin(a,b,s)
    origin = JOINTS[name+"_eye"]
    edge_y = origin[1]-depth(edge_x-34.,edge_z-origin[2],s)
    # The medial canthus is a moist return against the nasal wall, not a
    # second sharp point at the globe's equator.
    edge_y -= 2.63*g(a+1.,.126)
    r = np.array(_RADII[skin.size.rings])[:,None]
    x = edge_x + (s*pts[None,:,0]-edge_x)*r
    z = edge_z + (pts[None,:,2]-edge_z)*r
    z -= .98*g(r-.33,.17)*np.maximum(0.,b)*g(a+.28,.69)*ramp(r,0.,.14)
    y = skull(x_to_u(x*s,z),z)[...,1]
    upper = ramp(b,-.24,.24)
    lower = 1.-upper
    soft = .11+.89*np.abs(b)**1.07
    # The visible lid glides over the globe first and only then blends
    # towards the orbital rim. The inner lip turns back into the sac.
    hold = upper*ramp(r,.03,.50) + lower*ramp(r,.08,.73)
    guide = edge_y + 3.4*r**1.45
    y = y*hold+guide*(1.-hold)
    y -= (_TOP(r)*upper + .82*_LOW(r)*lower)*soft
    y -= 2.53*upper*g(r-.43,.16)*g(a+.18,.69)
    y -= .69*upper*g(r-.48,.18)*g(a-.62,.31)
    y += .43*g(a+.55,.30)*lower*g(r-.52,.13)
    y += .44*g(a-.79,.24)*lower*g(r-.31,.09)
    y += .37*g(a-.83,.22)*upper*g(r-.63,.075)
    y += .84*g(a-.51,.42)*lower*g(r-.54-.13*a-.03*s,.074)
    y += .57*g(a-.61,.37)*lower*g(r-.72-.09*a+.013*s,.055)
    y -= .42*g(a+.7,.18)*upper*g(r-.25,.13)
    y -= .42*g(a+.92,.12)*lower*g(r-.04,.15)
    y -= .52*g(a+.46,.32)*upper*g(r-.38,.12)
    y -= (.67-.12*s)*g(a-.21,.51)*lower*g(r-.46,.13)
    y += .68*g(a-.24,.54)*lower*g(r-.63,.076)
    y += .64*g(x-28.,11.)*g(z-1751.+.52*(x-22.)-.26*s,1.84)*lower
    y -= .27*g(a-.41,.32)*lower*g(r-.76,.10)
    y -= .69*g(a+.31,.55)*upper*g(r-.39,.12)
    y += .38*g(a-.44,.34)*lower*g(r-.21-.071*a,.086)
    y += .49*g(a-.91,.22)*g(r-.47+.08*s,.13)
    # A lip only needs the lower bound inside the actual eye's projection.
    in_ball = ((x-34.)/RX)**2+((z-origin[2])/RZ)**2
    y = np.where(in_ball<1., np.minimum(y,origin[1]-depth(x-34.,z-origin[2],s)-.035),y)
    xyz = np.stack((s*x,y,z),axis=-1)
    edge = xyz[-1].copy()
    edge[:,1] = edge_y+1.25+2.79*g(a+1.,.138)
    edge[:,0] -= s*.14*a
    edge[:,2] -= .18*b
    xyz = np.concatenate((xyz,edge[None]))
    uv = np.stack((x_to_u(x*s,z),z),axis=-1)
    # Shrink the whole chart around a point inside the aperture. An
    # independent offset in angle can invert tiny triangles at the duct.
    centre_uv = np.array([x_to_u(s*34.,1757.5),1757.5])
    uv = np.concatenate((uv,(.987*uv[-1]+.013*centre_uv)[None]))
    tint = np.ones_like(xyz)
    tint[-2:,:,1:] *= [.71,.69]
    tint[-1,:,0] *= .9
    tint[-3:,:,1:] *= 1.-.28*g(a+1.,.10)[None,:,None]
    skin.stitch(key,xyz,uv,tint)
    return (_lash(name,s,xyz,r,skin.size),_tear(name,s,xyz,skin.size))


def _arcs(n,s):
    step = s*np.arange(n//2+1)
    mid = n//2 if s>0 else 0
    return (mid-step)%n,(mid+step)%n


def _tear(name,s,xyz,size):
    """Fleshy caruncle rising from the lid folds and the wet lower margin."""
    up,lo = _arcs(size.eye,s)
    count = max(2,round(.094*size.eye))
    steps = {4:12,2:7,1:5,0:3,-1:3}[size.rings]
    # The two borders are the actual moving lid edges, including the
    # shared point deep in the corner. Return the outer lip onto the globe.
    root = xyz[-2,up[0]]
    low,high = [xyz[-2,indices[1:count+1]] for indices in (lo,up)]
    f = np.linspace(0.,1.,steps)[:,None]
    u = np.linspace(1./count,1.,count)[None,:]
    mound = low+(high-low)*f[...,None]
    bulge = np.sin(f*np.pi)*np.sqrt(u)
    mound[...,0] += s*bulge*(.31*g(u-.57,.28)-.23*ramp(u,.72,1.))
    mound[...,1] -= bulge*(.81*g(u-.48,.31)+.52*g(u-.84,.12))
    depth0 = -154.-depth(s*mound[...,0]-34.,mound[...,2]-1758.,s)
    mound[...,1] = np.minimum(mound[...,1],depth0-.036)
    mound[...,1] += ramp(u,.87,1.)*(depth0+.047-mound[...,1])*bulge
    v = np.vstack((root,mound.reshape(-1,3)))
    uv = np.vstack(([0.,.24],np.stack(np.broadcast_arrays(u,.24+.44*(f-.5)*u),axis=-1).reshape(-1,2)))
    idx = np.arange(1,len(v)).reshape(steps,count)
    cap = np.column_stack((np.zeros(steps-1,int),idx[:-1,0],idx[1:,0]))
    faces = np.vstack((cap,bands(idx,wrap=False)))
    tint = .77+.23*bulge
    color = np.vstack(([.62,.31,.29],tint.reshape(-1,1)*[1.,.79,.76]))
    arc = xyz[-2,lo[count:-1]]
    t = np.linspace(0.,1.,len(arc))[None,:]
    k = np.linspace(0.,1.,max(2,steps//2))[:,None]
    span = (.12+.17*np.sin(t*np.pi))*(.4+.6*ramp(t,0.,.13))
    line = np.broadcast_to(arc,(len(k),*arc.shape)).copy()
    line[...,2] += k*span
    end = -154.-depth(s*line[...,0]-34.,line[...,2]-1758.,s)
    line[...,1] += k*(end+.064-line[...,1])-.082*np.sin(k*np.pi)
    ids = np.arange(len(v),len(v)+line.size//3).reshape(len(k),len(arc))
    faces = np.vstack((faces,bands(ids,wrap=False)))
    v = np.vstack((v,line.reshape(-1,3)))
    uv = np.vstack((uv,np.stack(np.broadcast_arrays(t,.55+.45*k),axis=-1).reshape(-1,2)))
    color = np.vstack((color,np.ones((line.size//3,3))*[1.,.97,.99]))
    if s<0:
        faces = faces[:,::-1]
        uv[:,0] = 1.-uv[:,0]
    return Part("face_"+name+"_tear","face","tear",v,faces,uv,
                normals(v,faces),color,bind="head",two_sided=True)


def _lash(name,s,xyz,r,size):
    n,steps,radius = {4:(118,6,.049),2:(74,4,.064),1:(43,3,.079),
                      0:(24,2,.108),-1:(13,2,.137)}[size.rings]
    rng = np.random.default_rng(632+s)
    q = np.linspace(0.,1.,steps)[None,:]
    bank = []
    for j,indices in enumerate(_arcs(size.eye,s)):
        start = np.argmin(np.abs(r[:,0]-(.067 if j else .036)))
        arc = xyz[start,indices]
        num = max(3,round(.48*n)) if j else n
        wobble,length,sweep,curl = rng.uniform(-1.,1.,(4,num,1))
        lo = .22 if j else .123
        t = lo+(.997-lo)*(np.arange(num)[:,None]+.52+.29*wobble)/num
        # Arc interpolation preserves the precise seating of every root.
        a = np.arccos(1.-2.*t)/np.pi
        x,y,z = (np.interp(a,np.linspace(0.,1.,len(arc)),row) for row in arc.T)
        fan = .53+.47*ramp(t,.14,.58)
        x = x+s*fan*(1.83*(t-.25)+.68*sweep)*q
        y = y-(2.36 if j else 3.84)*fan*(1.+.36*length)*q
        if j:
            z = z-fan*(1.23+.59*curl)*q
        else:
            z = z-fan*(2.63*q-(2.0+.69*curl)*q**2)
        strip = np.repeat(np.stack((x,y,z),axis=-1)[...,None,:],2,axis=2)
        strip[...,0] += (.67 if j else 1.)*radius*(1.-.87*q[...,None])*[-1.,1.]
        bank.append(strip)
    strips = np.concatenate(bank)
    idx = np.arange(strips.size//3).reshape(len(strips),steps,2)
    l,r = idx[:,:-1,0],idx[:,:-1,1]
    faces = np.stack((l,l+2,r,l+2,r+2,r),axis=-1).reshape(-1,3)
    strips = strips[_groom(strips,faces)]
    faces = faces[:len(strips)*(steps-1)*2]
    uv = np.empty_like(strips[...,:2])
    uv[...,0] = q[...,None]
    uv[...,1] = (np.arange(len(strips))[:,None,None]+[.05,.95])/len(strips)
    v = strips.reshape(-1,3)
    return Part("face_"+name+"_lash","face","lash",v,faces,uv.reshape(-1,2),
                normals(v,faces),bind="head",two_sided=True)


def _surface_projection(skin,x,z):
    """First contact on the actual triangulated brow, even at far levels."""
    tris = skin.vertices[skin.faces]
    mask = (tris[:,:,1].min(axis=1)<-105.) & (tris[:,:,2].min(axis=1)<1786.)
    mask &= tris[:,:,2].max(axis=1)>1759.
    tris = tris[mask]
    nn = skin.normals[skin.faces[mask]]
    mean = tris.mean(axis=1)[:,[0,2]]
    q = np.column_stack((x.ravel(),z.ravel()))
    _, nbr = cKDTree(mean).query(q,k=min(34,len(mean)))
    a,b,c = tris[nbr].transpose((2,0,1,3))
    d,e = b-a,c-a
    px,pz = q[:,0,None]-a[:,:,0],q[:,1,None]-a[:,:,2]
    area = d[:,:,0]*e[:,:,2]-d[:,:,2]*e[:,:,0]
    den = np.where(np.abs(area)>1e-10,area,1.)
    l = (px*e[:,:,2]-pz*e[:,:,0])/den
    m = (pz*d[:,:,0]-px*d[:,:,2])/den
    valid = (l>=-1e-7)&(m>=-1e-7)&(l+m<=1.0000001)&(area>1e-10)
    y = a[:,:,1]+l*d[:,:,1]+m*e[:,:,1]
    out = np.min(np.where(valid,y,np.inf),axis=1)
    if not np.isfinite(out).all():
        raise ValueError(f"Missing brow projection at {q[~np.isfinite(out)][0]}")
    best = np.argmin(np.where(valid,y,np.inf),axis=1)
    take = (np.arange(len(q)),best)
    weights = np.stack((1.-l[take]-m[take],l[take],m[take]),axis=1)
    direction = (nn[nbr[take]]*weights[...,None]).sum(axis=1)
    direction /= np.linalg.norm(direction,axis=1,keepdims=True)
    return out.reshape(x.shape),direction.reshape(*x.shape,3)


def brow_paths(s, count, steps, seed=143):
    """Medial hairs sweep up, turning out and downward at the temple."""
    rng = np.random.default_rng(seed+s)
    u,v,length,rake,lift,colour = rng.uniform(-1.,1.,(6,count,1))
    t = np.linspace(0.,1.,steps)[None,:]
    root = 14.8 + 40.7*((u+1.)*.5)**1.05
    tip = (3.8+1.57*length)*(.58+.63*ramp(root,16.,32.)-.35*ramp(root,46.,58.))
    x = root + tip*t
    taper = (.71+.29*ramp(x,12.,19.))*(1.-.66*ramp(x,46.,61.))
    arch = brow_line(x,s) + .13*s -.22 + .28*np.sin(x*.79+.3*s)
    h = (4.24+.67*g(x-21.,8.)-1.15*ramp(x,28.,53.))*taper
    angle = -.31+.88*ramp(x,47.,20.)+.46*rake
    z = arch + h*((1.-.52*t)*v + angle*(t-.35)+.12*np.sin(2.81*t))
    z += .42*length+.71*lift*ramp(x,46.,61.)+1.07*t*g(x-22.,9.)
    # The lower fibres lie along the compressed margin of the brow pad.
    # Ease up over the canthus and the moving upper lid.
    margin = arch - 3.48 + .17*lift
    z = margin + .85*np.logaddexp(0.,(z-margin)/.85)
    return x,z,lift,colour


def _groom(fibres, faces):
    """Accept a sparse layer of raised hairs without tangled ribbons.

    Each candidate is a short connected strip. Reject a crossing with a
    previously accepted strand as a whole, preserving both tapered ends.
    Test at the same precision as the delivery mesh.
    """
    from greenware.measure.surface import crossing_pairs
    n,steps = fibres.shape[:2]
    triangles = fibres.reshape(-1,3)[faces]*.001
    # A local coordinate system retains smaller gaps than a metre-high
    # world transform. Test there too, including an extra edge allowance
    # around each shaft before its width is finalized.
    local = triangles-triangles.mean(axis=(0,1))
    margin = fibres-fibres.mean(axis=2,keepdims=True)
    margin *= .055+.002/np.maximum(.002,np.linalg.norm(margin,axis=-1,keepdims=True))
    envelope = local+margin.reshape(-1,3)[faces]*.001
    contact = np.zeros((n,n),bool)
    for tri in (local,envelope,triangles.astype('f4').astype(float)):
        pairs = crossing_pairs(tri)
        if pairs is None:
            raise ValueError("Too many overlapping candidates to comb the brow")
        for a,b,*_ in pairs:
            contact[a//(2*steps-2),b//(2*steps-2)] = True
    contact |= contact.T
    take = np.zeros(n,bool)
    for i in range(n):
        take[i] = not np.any(contact[i,:i]&take[:i]) and not contact[i,i]
    return take


def brow(skin,name,s,size):
    count,steps,radius = {4:(507,8,.051),2:(314,6,.069),1:(179,5,.078),
                          0:(58,3,.137),-1:(18,3,.20)}[size.rings]
    x,z,lift,tone = brow_paths(s,count,steps)
    # Section normal in the front plane. The two banks of each tapered
    # fibre are seated separately on the triangulated brow.
    t = np.linspace(0.,1.,steps)[None,:]
    dx,dz = np.gradient(x,axis=1),np.gradient(z,axis=1)
    w = radius*(1.-.82*t**1.57)/np.hypot(dx,dz)
    offset = np.array([-1.,1.])
    x = s*(x[...,None]-(w*dz)[...,None]*offset)
    z = z[...,None]+(w*dx)[...,None]*offset
    y,direction = _surface_projection(skin,x,z)
    rise = .047+(.73+.31*lift)*t+.16*np.sin(2.8*t)
    # Roll alternately into and away from the skull. This breaks a flat
    # reflection across neighbouring hairs without detaching their roots.
    roll = (.51+.19*tone)*np.sign(lift)*radius*(1.-.82*t**1.57)
    length = rise[...,None]+roll[...,None]*offset
    v = np.stack((x,y,z),axis=-1)+length[...,None]*direction
    idx = np.arange(count*steps*2).reshape(count,steps,2)
    l,r = idx[:,:-1,0],idx[:,:-1,1]
    f = np.stack((l,l+2,r,l+2,r+2,r),axis=-1).reshape(-1,3)
    if s<0:
        f = f[:,::-1]
    take = _groom(v,f)
    count = int(take.sum())
    v,tone = v[take],tone[take]
    f = f[:count*(steps-1)*2]
    uv = np.empty_like(v[...,:2])
    uv[...,0] = (t if s>0 else 1.-t)[...,None]
    uv[...,1] = (np.arange(count)[:,None,None]+.5+.41*offset)/count
    color = np.clip(.61+.27*t+.23*tone,.22,1.)
    color = np.broadcast_to(color[...,None,None],v.shape)
    v = v.reshape(-1,3)
    return Part("face_"+name+"_brow","face","brow",v,f,uv.reshape(-1,2),
                normals(v,f),color.reshape(-1,3),bind="head",two_sided=True)
