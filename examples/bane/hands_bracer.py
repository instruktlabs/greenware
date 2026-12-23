"""Fitted leather on the character's right forearm. Units are millimetres.

The forearm sampler and the hand's shared subdivision cage carry a continuous
hide across the wrist. Hardware and sewing follow paths over the same hide.
Angles start toward the front of the figure and turn under the forearm.
"""
from __future__ import annotations
import numpy as np
from scipy.spatial import cKDTree
from scipy.sparse import coo_matrix
from scipy.interpolate import LinearNDInterpolator
from scipy.ndimage import gaussian_filter1d
import igl

TILE_MM=128.
from surface import Part
from frame import DETAIL
from hands_mesh import unit,normals,chart


def _ease(t):
    t=np.clip(t,0.,1.)
    return t*t*(3.-2.*t)


def _g(d,w):
    return np.exp(-np.minimum(100.,(d/w)**2))


def _level(detail,study,game,master,mid,far):
    return (study,game,master,mid,far)[DETAIL.index(detail)]


def _strap_weights(xyz):
    w=_ease((-xyz[:,0]-700.)/44.)
    return {'right_lower_arm':1.-w,'right_hand':w}


def _part(name,material,xyz,tri,uv,w=None,n=None,colors=None):
    if n is None:
        n=normals(xyz,tri)
    if w is None:
        w=_strap_weights(xyz)
    w={bone:a for bone,a in w.items() if np.max(a)>0.}
    return Part('bracer_'+name,'right_bracer',material,xyz,tri,uv=uv,normals=n,
                colors=colors,weights=w)


def _make_strips(grid):
    """Grid[i,j], two triangles per rectangle, normal in the i cross j direction."""
    a,b,c,d=grid[:-1,:-1],grid[1:,:-1],grid[1:,1:],grid[:-1,1:]
    return np.stack((a,b,c,a,c,d),axis=-1).reshape(-1,3)


def _loops(f):
    """Boundary rings, wound in face order."""
    a=f.ravel()
    b=np.roll(f,-1,axis=1).ravel()
    n=int(a.max())+1
    key=np.minimum(a,b)*n+np.maximum(a,b)
    _,start,count=np.unique(key,return_index=True,return_counts=True)
    outer=start[count==1]
    nxt=dict(zip(a[outer],b[outer]))
    result=[]
    while nxt:
        k=min(nxt)
        loop=[k]
        while True:
            k=nxt.pop(k)
            if k==loop[0]:
                break
            loop.append(k)
        result.append(np.array(loop,dtype=int))
    return result


def _arm(d,phi,offset=0.):
    from torso import arm_skin
    d,phi,r=np.broadcast_arrays(d,phi,offset)
    data=arm_skin(np.minimum(d,698.),phi,-1)
    dt=np.maximum(d-698.,0.)
    ca,sa=np.cos(phi),np.sin(phi)
    move=np.stack((-dt,dt*(-.17+.05*ca),dt*(-.02+.025*sa)),axis=-1)
    radial=np.stack((0.*d,-ca,-sa),axis=-1)
    return data+move+radial*r[...,None]


def _surface(detail,build):
    # Retain the exact skin triangulation, including the interpolation
    # of the thumb opposition weights across the thenar fold.
    p,f,t,w,bones,wrist=build('right',-1,detail,carrier=True)
    p[:,0]*=-1.
    f=f[:,::-1].copy()
    keep=t[:,1]==1
    use,tri=np.unique(f[keep],return_inverse=True)
    v=p[use]
    weights=w[use]
    marks=t[keep,0]
    wrist=np.searchsorted(use,wrist)
    count=len(wrist)
    phi=np.arange(count)*(2.*np.pi/count)
    m=_level(detail,21,12,36,8,6)
    # Bias axial loops towards the turned proximal cuff.
    s=np.linspace(0.,1.,m,endpoint=False)[:,None]
    lo=565.5+1.8*np.sin(phi-.5)+2.7*np.cos(2.*phi)+1.6*np.sin(3.*phi+.3)
    d=lo+(698.-lo)*(s-.085*np.sin(np.pi*s))
    arm=_arm(d,phi)
    rows=np.arange(m*count).reshape(m,count)+len(v)
    grid=np.vstack((rows,wrist))
    added=_make_strips(np.column_stack((grid,grid[:,0])))
    tri=np.vstack((tri,added))
    marks=np.r_[marks,np.tile(np.repeat((0,1),count),m)]
    sleeve_weights=np.zeros((arm.size//3,len(bones)))
    sleeve_weights[:,0]=1.
    return (np.vstack((v,arm.reshape(-1,3))),tri,marks,
            np.vstack((weights,sleeve_weights)),bones)


def _soften(v,n,faces,steps):
    keys=np.concatenate([faces[:,[0,1]],faces[:,[1,2]],faces[:,[2,0]]])
    m=coo_matrix((np.ones(len(keys)),keys.T),shape=(len(v),len(v))).tocsr()
    m=m+m.T
    deg=np.maximum(1.,np.asarray(m.sum(axis=1)))
    for _ in range(steps):
        n=unit(n+.75*(m@n/deg-n))
    return n


def _web(v,n,w,detail):
    # A leather saddle across the first web distributes the load of thumb
    # opposition over a broader area than bare skin. Smooth both its surface
    # normals and its skin weights in a neighbourhood of fixed physical size.
    x,y,z=v.T
    effect=_g(x+786.,17.)*_g(y+116.,17.)*_g(z-1420.,27.)
    selected=np.flatnonzero(effect>.015)
    m=cKDTree(v[selected]).sparse_distance_matrix(cKDTree(v),23.,output_type='coo_matrix')
    m.data=_g(m.data,13.)
    m=m.tocsr()
    scale=np.asarray(m.sum(axis=1))
    a=effect[selected,None]
    n[selected]=unit(n[selected]*(1.-a)+a*unit(m@n))
    # The finest cut follows the tight return under the first interdigital
    # crease. Spread the load a little farther across that inner fold.
    pressure=.41 if detail=='master' else .28
    w[selected]+= pressure*a*(m@w/scale-w[selected])
    spill=np.flatnonzero((w>0).sum(axis=1)>4)
    if len(spill):
        drop=np.argsort(w[spill],axis=1,kind='stable')[:,:-4]
        w[spill[:,None],drop]=0.
        w/=w.sum(axis=1,keepdims=True)
    return n,effect


def _shell_offsets(v,f,detail,w):
    n=normals(v,f)
    x,y,z=v.T
    d=-x
    # Give the leather a broad contact footprint. Following every skin
    # crease directly makes an offset surface turn through itself.
    smooth=_soften(v,n.copy(),f,_level(detail,9,4,18,3,2))
    a=_ease((d-700.)/29.)
    radial=unit(v-np.column_stack((x,-58.-.18*(d-698.),1448.-.015*(d-698.))))
    n=unit(smooth*a[:,None]+radial*(1.-a[:,None]))
    n,web=_web(v,n,w,detail)
    ang=np.arctan2(1448.-z,-58.-y)
    tooth=.25*np.sin(.174*d+1.35*np.sin(3.*ang))+.14*np.sin(.37*d-4.*ang)
    # Soft break over the wrist where the hard forearm panel ends.
    tooth+=.78*_g(d-727.-4.1*np.sin(ang*2.),4.1)
    tooth+=.48*_g(d-739.-3.9*np.cos(ang*2.),3.7)
    # The turned thumb seam sits higher than the thin lining.
    tooth+=.58*_g(y+136.,14.)*_g(z-1426.,38.)
    extra=_level(detail,.0,.35,0.,.6,1.35)
    inner=1.8+extra+.55*a
    outer=inner+3.15+tooth
    base=v-web[:,None]*np.array([0.,1.6,.2])
    # Let the far hem span the hollows between knuckles. A stiffened edge
    # follows the arch of the hand instead of outlining each bone.
    lip=max(_loops(f),key=lambda ids:d[ids].mean())
    edge=base[lip]
    pitch=np.linalg.norm(edge-np.roll(edge,1,axis=0),axis=1).mean()
    rounded=gaussian_filter1d(edge,8.3/pitch,axis=0,mode='wrap')
    lift=np.maximum(-.38,((rounded-edge)*n[lip]).sum(axis=1)+1.75)
    changed=(d>797.)&(n[:,2]>.15)
    dist,near=cKDTree(edge).query(v[changed],k=3)
    weights=_g(dist,7.)
    delta=(weights*lift[near]).sum(axis=1)/np.maximum(1.e-9,weights.sum(axis=1))
    base[changed]+=n[changed]*(delta*_g(dist[:,0],11.))[:,None]
    return base+inner[:,None]*n,base+outer[:,None]*n,n


def _panels(name,material,xyz,tri,tags,w,bones,flip=False):
    face=tri[:,::-1].copy() if flip else tri
    vv=[];ff=[];uu=[]
    offset=0
    for i in np.unique(tags):
        used,loc=np.unique(face[tags==i],return_inverse=True)
        uv=chart(xyz[used],loc,int(i),physical=True)
        uv=2.+(uv+np.array([i*21.73,i*13.41]))/TILE_MM
        vv.append(used)
        ff.append(loc+offset)
        uu.append(uv)
        offset+=len(used)
    ids=np.concatenate(vv)
    attrs={b:w[ids,i] for i,b in enumerate(bones)}
    x,y,z=xyz.T
    d=-x
    if flip:
        color=np.broadcast_to([.72,.66,.61],xyz.shape)
    else:
        # Tend to the high points at the thumb and the turned cuff. The
        # darker dye remains intact in hollows and under overlapping wraps.
        exposed=_g(d-568.,6.)+.85*_g(d-816.,10.)
        exposed+=.9*_g(y+139.,17.)*_g(d-760.,35.)
        broken=.67+.19*np.sin(d*.72+z*.26)+.14*np.cos(y*.93-.29*z)
        wear=np.minimum(1.,exposed*broken)
        color=np.array([.79,.73,.69])+np.outer(wear,[.21,.26,.30])
    return _part(name,material,xyz[ids],np.vstack(ff),np.vstack(uu),attrs,normals(xyz,face)[ids],
                 color[ids].copy())


def _turns(inner,outer,loops,w,bones):
    v=[];f=[];uv=[];weights=[]
    offset=0
    for j,loop in enumerate(loops):
        ids=np.r_[loop,loop[:1]]
        width=np.cumsum(np.r_[0.,np.linalg.norm(np.diff(outer[ids],axis=0),axis=1)])
        for k,points in enumerate((outer,inner)):
            v.append(points[ids])
            uv.append(1.+np.c_[width,width*0.+12.*j-3.3*k]/TILE_MM)
            weights.append(w[ids])
        idx=np.arange(2*len(ids)).reshape(2,-1)
        f.append(_make_strips(idx)+offset)
        offset+=idx.size
    w=np.vstack(weights)
    return _part('turned_edges','hide',np.vstack(v),np.vstack(f),np.vstack(uv),
                 {b:w[:,k] for k,b in enumerate(bones)})


def _centre(d):
    return -58.-.18*(d-698.),1448.-.015*(d-698.)


class _Leather:
    """Sample shaped leather panels on the existing bound shell."""
    def __init__(self,detail,xyz,f,tags,w,bones):
        self.detail=detail
        self.bones=bones
        self.parts={}
        self.panels={'outside':[(xyz,f,w)]}
        use=np.unique(f[tags<2])
        d=-xyz[use,0]
        yc,zc=_centre(d)
        dy=yc-xyz[use,1]
        dz=zc-xyz[use,2]
        phi=np.mod(np.arctan2(dz,dy),2*np.pi)
        data=np.column_stack((np.hypot(dy,dz),w[use]))
        # Keep copies across the angular seam for continuous interpolation.
        idx=np.r_[np.flatnonzero(phi>4.2),np.arange(len(d)),np.flatnonzero(phi<2.1)]
        angles=np.r_[phi[phi>4.2]-2*np.pi,phi,phi[phi<2.1]+2*np.pi]
        coords=np.column_stack((d[idx],angles*46.))
        self.data=data[idx]
        self.eval=LinearNDInterpolator(coords,self.data)
        self.tree=cKDTree(coords)

    def level(self,*values):
        return _level(self.detail,*values)

    def fit(self,d,phi,lift=0.):
        d,phi,lift=np.broadcast_arrays(d,phi,lift)
        coords=np.column_stack((d.ravel(),np.mod(phi.ravel(),2*np.pi)*46.))
        raw=self.eval(coords)
        missing=~np.isfinite(raw[:,0])
        if missing.any():
            raw[missing]=self.data[self.tree.query(coords[missing])[1]]
        r=raw[:,0].reshape(d.shape)+lift
        yc,zc=_centre(d)
        radial=np.stack((0.*d,-np.cos(phi),-np.sin(phi)),axis=-1)
        xyz=np.stack((-d,yc,zc),axis=-1)+radial*r[...,None]
        return xyz,radial,raw[:,1:].reshape((*d.shape,-1))

    def add(self,key,mat,xyz,f,uv,w,n=None,color=None):
        p=np.asarray(xyz).reshape(-1,3)
        if n is None:
            n=normals(p,f)
        if color is None:
            color=np.ones_like(p)
        self.parts.setdefault((key,mat),[]).append((p,f,uv.reshape(-1,2),w.reshape(-1,len(self.bones)),
                                                   n.reshape(-1,3),color.reshape(-1,3)))

    def emit(self):
        for (name,mat),items in self.parts.items():
            vv=[];ff=[];uu=[];ww=[];nn=[];cc=[]
            m=0
            for j,(p,f,uv,w,n,c) in enumerate(items):
                vv.append(p)
                ff.append(f+m)
                uu.append(1.+(uv+np.array([(j*53.)%128.,(j*31.)%128.]))/TILE_MM)
                ww.append(w);nn.append(n);cc.append(c)
                m+=len(p)
            w=np.clip(np.vstack(ww),0.,1.)
            spill=np.flatnonzero((w>0).sum(axis=1)>4)
            if len(spill):
                drop=np.argsort(w[spill],axis=1,kind='stable')[:,:-4]
                w[spill[:,None],drop]=0.
            w/=w.sum(axis=1,keepdims=True)
            yield _part(name,mat,np.vstack(vv),np.vstack(ff),np.vstack(uu),
                        {name:w[:,i] for i,name in enumerate(self.bones)},np.vstack(nn),
                        np.vstack(cc))

    def cord(self,key,mat,path,guide,w,radius,sides,closed=False,flatten=1.,tone=1.):
        """Round piping or a short run of braided lace. Bury open ends."""
        if closed:
            tangent=unit(np.roll(path,-1,axis=0)-np.roll(path,1,axis=0))
        else:
            tangent=unit(np.gradient(path,axis=0))
        across=unit(np.cross(tangent,guide))
        up=np.cross(across,tangent)
        a=np.arange(sides+1)[:,None,None]*(2*np.pi/sides)
        cs,sn=np.cos(a),np.sin(a)
        p=path+radius*(cs*up*flatten+sn*across)
        n=unit(cs*up/flatten+sn*across)
        p[-1]=p[0]
        n[-1]=n[0]
        if closed:
            p=np.concatenate((p,p[:,:1]),axis=1)
            n=np.concatenate((n,n[:,:1]),axis=1)
            path=np.vstack((path,path[:1]))
            w=np.vstack((w,w[:1]))
        arc=np.cumsum(np.r_[0.,np.linalg.norm(np.diff(path,axis=0),axis=1)])
        u,v=np.meshgrid(np.linspace(0.,2*np.pi*radius,sides+1),arc,indexing='ij')
        idx=np.arange(u.size).reshape(u.shape)
        self.add(key,mat,p,_make_strips(idx),np.stack((u,v),axis=-1),
                 np.broadcast_to(w,(*u.shape,w.shape[1])),n,np.full_like(p,tone))

    def line(self,key,mat,d,phi,lift,r,sides,flat=1.,tone=1.):
        path,n,w=self.fit(d,phi,lift)
        self.cord(key,mat,path,n,w,r,sides,flatten=flat,tone=tone)

    def seat(self,panel,idx,points):
        """Place stitches and hardware on the tessellated leather grain side."""
        v,f,w=self.panels[panel][idx]
        _,face,xyz=igl.point_mesh_squared_distance(points.reshape(-1,3),v,f)
        tri=f[face]
        a,b,c=v[tri].transpose(1,0,2)
        bary=igl.barycentric_coordinates(xyz,a,b,c)
        radial=unit(np.cross(b-a,c-a))
        weights=(w[tri]*bary[...,None]).sum(axis=1)
        return xyz.reshape(points.shape),radial.reshape(points.shape),weights.reshape((*points.shape[:-1],-1))

    def panel(self,name,mat,centre,width,lo,hi,seat,thickness,*,lean=0.,curve=0.,corners=5.,bulge=.8):
        """Turned rectangular panel following a radial section of the forearm."""
        length=(hi-lo)*max(38.,54.-.10*(centre-580.))
        step=self.level(6.,12.,3.6,18.,17. if name=='palm' else 31.)
        if name=='palm':
            # A flat chord between distant samples can disappear into the
            # extensor tendons. Preserve the roll around the knuckle rim.
            step=self.level(5.2,7.2,3.6,12.,17.)
        tiny=self.detail in ('mid','far')
        def samples(extent,rounded=False):
            if tiny:
                return np.linspace(0,extent,max(3,int(np.ceil(extent/step))+1))
            c=min(corners,extent*.22)
            if rounded:
                bevel=c*np.array([0.,.23,.56] if self.detail!='game' else [0.,.37])
                return np.r_[bevel,np.linspace(c,extent-c,max(3,int(np.ceil(extent/step)))),extent-bevel[::-1]]
            return np.r_[0.,np.linspace(c,extent-c,max(3,int(np.ceil(extent/step)))),extent]
        u,v=np.meshgrid(samples(width),samples(length,True),indexing='ij')
        edge=np.minimum(v,length-v)
        c=min(corners,width*.22,length*.22)
        inset=c-np.sqrt(np.maximum(0.,c*c-np.maximum(0.,c-edge)**2))
        s=(v/length)
        uu=u/width
        phi=lo+(hi-lo)*s
        d=centre+(uu-.5)*(width-2*inset)+lean*(s-.5)+curve*np.sin(s*np.pi)
        dist=np.minimum(np.minimum(u,width-u),edge)
        # Compressed turned edges and a broad convex grain side.
        ridge=bulge*np.sin(np.pi*uu)*np.sin(np.pi*s)**.4
        ridge+=.18*np.sin(3*phi+.2*d)*np.sin(np.pi*uu)
        # Leather curls at a returned end and compresses on the stitch line.
        if name in ('bands','wraps'):
            ridge+=.68*_g(edge-2.4,3.2)*(.78+.22*np.sin(3.*uu))
            ridge-=.38*_g(dist-4.3,1.65)
            ridge+=.32*_g(edge-11.,2.2)*(.4+.6*np.sin(d*.19))
        ridge-=np.minimum(.92,thickness*.33)*_g(dist,1.35)
        base,radial,w=self.fit(d,phi,seat)
        if name=='palm' and not tiny:
            # Resolve the rounded cuff against its actual triangles.
            # Keep the leather cutting pattern while adjusting the height.
            actual,_,_=self.seat('outside',0,base)
            gap=np.sum((actual-base)*radial,axis=-1)
            base+=radial*(np.clip(gap,-.6,1.65)+seat)[...,None]
            ridge+=.41*_g(u-width,3.)
        top=base+(thickness+ridge)[...,None]*radial
        idx=np.arange(u.size).reshape(u.shape)
        faces=_make_strips(idx)
        uv=np.stack((u,v),axis=-1)
        edge_wear=_g(dist,2.7)*(.68+.22*np.cos(d*.72+phi*14.)+.1*np.sin(d*.36-8.*phi))
        pressure=.075*_g(dist-4.1,2.1)
        tone=(.76+.22*edge_wear-pressure+.04*np.sin(7*phi+d*.1))[...,None]
        colour=tone*np.array([1.,.96,.94])+edge_wear[...,None]*np.array([0.,.055,.074])
        self.panels.setdefault(name,[]).append((top.reshape(-1,3),faces,w.reshape(-1,w.shape[-1])))
        # End grain has separate normal and UV seams, with real thickness.
        ring=np.r_[idx[:,0],idx[-1,1:],idx[-2::-1,-1],idx[0,-2:0:-1]]
        loop=np.r_[ring,ring[:1]]
        path=top.reshape(-1,3)[loop]
        arc=np.cumsum(np.r_[0.,np.linalg.norm(np.diff(path,axis=0),axis=1)])
        topn=normals(top.reshape(-1,3),faces)
        dr=radial.reshape(-1,3)[ring]
        tangent=unit(np.roll(path[:-1],-1,axis=0)-np.roll(path[:-1],1,axis=0))
        rim=unit(np.cross(tangent,dr))
        topn[ring]=unit(topn[ring]+.39*rim)
        self.add(name,mat,top,faces,uv,w,n=topn,color=np.minimum(1.,colour))
        underside=base.reshape(-1,3)[loop]
        rolled=(self.detail in ('study','master') or (name in ('bands','wraps','palm') and self.detail=='game'))
        if rolled:
            roll=path[:-1]+.35*rim-.71*dr
            skirt=np.stack((path,np.vstack((roll,roll[0])),underside))
            grade=[.91,.64,.36]
            levels=[thickness,thickness-.79,0.]
        else:
            skirt=np.stack((path,underside))
            grade=[.76,.42]
            levels=[thickness,0.]
        edge_uv=np.stack([np.c_[arc,0.*arc+level] for level in levels])
        edge_faces=_make_strips(np.arange(len(loop)*len(levels)).reshape(len(levels),-1))
        sw=np.broadcast_to(w.reshape(-1,len(self.bones))[loop],(len(levels),len(loop),len(self.bones)))
        edge_n=normals(skirt.reshape(-1,3),edge_faces)
        if rolled:
            edge_n[:len(path)]=unit(topn[loop]+.25*edge_n[:len(path)])
        self.add(name,mat,skirt,edge_faces,edge_uv,sw,n=edge_n,
                 color=np.ones_like(skirt)*np.array(grade)[:,None,None])
        if self.detail!='far':
            self.add(name,mat,base,faces[:,::-1],uv[...,::-1],w,color=np.full_like(base,.59))


def _covers(leather):
    # Harder overlapping hide on the back of the forearm, with the softer
    # palm piece carried over the wrist. Gaps leave the supple foundation visible.
    leather.panel('guard','bracer',638.,133.,3.19,6.24,-.26,2.05,
                  lean=-2.1,curve=-1.6,corners=5.8,bulge=.62)
    leather.panel('palm','bracer',761.,92.,3.09,5.93,-.23,2.9,
                  lean=6.,curve=2.,corners=8.,bulge=1.65)
    # Three load-bearing straps have broad returned tongues at the back.
    for i,(d,width,lean) in enumerate(((612.,37.,4.6),(664.,32.,3.7),(711.,29.,-2.1))):
        leather.panel('bands','leather',d,width,3.015,5.85-i*.055,2.18,4.,
                      lean=lean,curve=-1.4,corners=5.2)
        leather.panel('wraps','bracer',d-1.,width-5.,.005,2.93,-.16,3.9,
                      lean=-lean,curve=-2.6,corners=4.)
    leather.panel('bands','leather',762.,32.,3.08,4.69,2.6,3.55,
                  lean=3.6,curve=-2.,corners=6.)
    leather.panel('wraps','bracer',759.,29.,2.40,2.93,-.18,3.95,
                  lean=.8,curve=.6,corners=4.9)


def _bindings(leather,outer,n,w,f,marks,loops):
    sides=leather.level(7,5,10,4,3)
    for loop in loops:
        hand=outer[loop,0].mean()<-700.
        thumb=outer[loop,1].mean()<-116.
        scale=1.75 if thumb else 1.86 if hand else 2.1
        path=outer[loop]-n[loop]*.36
        if thumb and leather.detail=='far':
            # Three-sided piping spans a wider chord at this distance.
            # Keep it out of the closing web while still biting the hem.
            path=outer[loop]+n[loop]*.27
            scale=1.06
        leather.cord('welts','hide',path,n[loop],w[loop],scale,sides,True,.91)
    if leather.detail=='far':
        return
    root=max(_loops(f[marks>=10]),key=lambda k:outer[k,1].mean())
    edge=outer[root]
    pitch=np.linalg.norm(edge-np.roll(edge,1,axis=0),axis=1).mean()
    path=gaussian_filter1d(edge,10.8/pitch,axis=0,mode='wrap')
    _,face_idx,points=igl.point_mesh_squared_distance(path,outer,f)
    corners=f[face_idx]
    a,b,c=outer[corners].transpose(1,0,2)
    bary=igl.barycentric_coordinates(points,a,b,c)
    up=unit((n[corners]*bary[...,None]).sum(axis=1))
    weight=(w[corners]*bary[...,None]).sum(axis=1)
    leather.cord('welts','hide',points+.73*up,up,weight,1.88,sides,True,.78)
    # Hide the edges of the paired reinforcement panels under raised binding.
    for angle in (6.238,3.193):
        d=np.linspace(576.,702.,leather.level(32,16,64,10,8))
        leather.line('welts','hide',d,angle,1.62,1.45,sides)
    d=np.linspace(722.,802.,leather.level(21,12,47,8,6))
    # Turn the welt back into the grain so no open core faces the hand.
    d=np.r_[d[0]-1.8,d,d[-1]+1.65]
    lift=np.full_like(d,2.05)
    lift[[0,-1]]=-.24
    leather.line('welts','hide',d,5.93,lift,1.5,sides)


def _eyelet(leather,p,n,w):
    """A rolled dark brass ferrule seated just proud of the strap."""
    count=leather.level(11,7,16,5,4)
    a=np.linspace(0.,2*np.pi,count+1)
    along=unit([-1.,0.,0.]+n*n[0])
    across=np.cross(n,along)
    ring=along*np.cos(a[:,None])+across*np.sin(a[:,None])
    ring[-1]=ring[0]
    rr=np.array([2.75,2.16,1.30])
    zz=np.array([-.64,.68,.10])
    points=p+ring[None,:,:]*rr[:,None,None]+n*zz[:,None,None]
    grid=np.arange(len(a)*len(rr)).reshape(len(rr),len(a))
    f=_make_strips(grid)[:,::-1]
    uv=np.stack(np.meshgrid(np.linspace(0.,1.,len(a)),np.linspace(0.,1.,len(rr))),axis=-1)
    weights=np.broadcast_to(w,(*grid.shape,w.shape[-1]))
    leather.add('eyelets','brass',points,f,uv,weights,color=np.full_like(points,.77))


def _closures(leather):
    if leather.detail=='far':
        return
    # Rear returns tie the four dorsal tongues to the underside wraps. The
    # exposed short crosses at the front fasten the lower laminated strip.
    for front in (False,True):
        for i,d in enumerate((611.,662.,710.,760.)[:3 if front else 4]):
            lo,hi=(.16,.50) if front else (2.758,3.185)
            shift=(.035,-.011,.014,-.053)[i]
            lo+=shift
            hi+=.54*shift
            radius=1.38 if front else 1.62
            loh,hih=(3.97,4.18) if front else (3.91,6.46)
            width=7.15 if i==0 else 6.5 if i==1 else 5.9
            for sign in (-1.,1.):
                k=d+sign*width
                start=leather.seat('wraps',i,leather.fit(k,lo,loh)[0])
                end=leather.seat('wraps' if front else 'bands',i,
                                 leather.fit(d-sign*width,hi,hih)[0])
                if leather.detail!='mid':
                    _eyelet(leather,*start)
                    _eyelet(leather,*end)
                u=np.linspace(0.,1.,leather.level(9,6,14,4,3))
                curve=np.sin(np.pi*u)
                xy=d+sign*width*(1.-2.*u)+curve*(.39*np.sin(2.*np.pi*u+i)+.43*np.sin(3.*i))
                phi=lo+(hi-lo)*u
                lift=loh+(hih-loh)*u
                lift+=(1.79 if sign>0 else 5.03)*curve**.59
                p,n,w=leather.fit(xy,phi,lift)
                for j,(corner,up,ww) in ((0,start),(-1,end)):
                    p[j]=corner-.77*up
                    n[j]=up
                    w[j]=ww
                leather.cord('laces','leather',p,n,w,radius,leather.level(6,4,8,3,3),
                             flatten=.85,tone=.94)
            if i in (0,2) and not front and leather.detail not in ('mid','far'):
                u=np.linspace(0.,1.,leather.level(8,5,12,4,3))
                angle=.24 if i==0 else .34
                xy=d+width+.89+u*(7.1+i)+1.46*np.sin(2.*np.pi*u)
                leather.line('laces','leather',xy,lo-.027-u*angle,
                             loh-.29+3.9*np.sin(np.pi*u),1.24,leather.level(6,4,8,3,3),.89)


def _stitching(leather,outer,n,w,loops):
    if leather.detail in ('far','mid'):
        return
    steps=leather.level(4,3,6,2,2)
    sides=leather.level(4,3,5,3,3)
    def run(path,normal,weights,pitch,panel,index):
        arc=np.cumsum(np.r_[0.,np.linalg.norm(np.diff(path,axis=0),axis=1)])
        times=int(arc[-1]/pitch)
        if times<1:
            return
        s=np.linspace(0.,1.,steps)
        at=arc[-1]*(np.arange(times)[:,None]+.11+.78*s)/times
        seg=np.searchsorted(arc,at)-1
        fraction=((at-arc[seg])/(arc[seg+1]-arc[seg]))[...,None]
        def lerp(values):
            return values[seg]+fraction*(values[seg+1]-values[seg])
        pos,up,weights=leather.seat(panel,index,lerp(path))
        sample=pos+up*(.59*np.sin(np.pi*s)-.26)[None,:,None]
        for strand,guide,ww in zip(sample,up,weights):
            leather.cord('saddlestitch','thread',strand,guide,ww,.56,sides,flatten=.86,tone=.71)
    # The broad tongues show their folded-back end and a short saddle-stitched
    # return down each side. Keep the thread slightly irregular in reveal.
    for i,(d,width,lean) in enumerate(((612.,37.,4.6),(664.,32.,3.7),(711.,29.,-2.1))):
        lo=3.015
        hi=5.85-i*.055
        ext=.45 if leather.detail=='game' else 1.
        for side in (-1.,1.):
            q=np.linspace(hi-ext*(hi-lo)+.15,hi-.17,36)
            t=(q-lo)/(hi-lo)
            axial=d+lean*(t-.5)-1.4*np.sin(np.pi*t)+side*(width*.5-3.7)
            profile=6.08+.36*np.sin(np.pi*t)**.4
            run(*leather.fit(axial,q,profile),5.55,'bands',i)
        axial=np.linspace(d-width*.5+8.+lean*.5,d+width*.5-8.+lean*.5,10)
        run(*leather.fit(axial,hi-.109,6.36),5.15,'bands',i)
    # Stitched leather extends past the actual end of the cuff guard.
    for key,d0,d1,phi,lift in (('guard',578.,698.,6.15,1.98),('palm',726.,803.,5.829,2.61)):
        d=np.linspace(d0,d1,41)
        run(*leather.fit(d,phi,lift),5.65,key,0)
    for loop in loops:
        ids=np.r_[loop,loop[0]]
        path=outer[ids]
        s=-1. if path[:,0].mean()<-700. else 1.
        if path[:,1].mean()<-112.:
            continue
        yc,zc=_centre(-path[:,0])
        phi=np.arctan2(zc-path[:,2],yc-path[:,1])
        run(*leather.fit(-path[:,0]+s*3.75,phi,.16),6.1,'outside',0)


def bracer(detail,build):
    v,f,marks,w,bones=_surface(detail,build)
    inner,outer,n=_shell_offsets(v,f,detail,w)
    loops=_loops(f)
    if len(loops)!=3:
        raise ValueError("The hand guard needs wrist, knuckle and thumb openings")
    leather=_Leather(detail,outer,f,marks,w,bones)
    _covers(leather)
    _bindings(leather,outer,n,w,f,marks,loops)
    _closures(leather)
    _stitching(leather,outer,n,w,loops)
    return [_panels('outside','bracer',outer,f,marks,w,bones),
            _panels('lining','hide',inner,f,marks,w,bones,True),
            _turns(inner,outer,loops,w,bones),*leather.emit()]
