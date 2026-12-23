"""Small fittings on local right, up, outward orthonormal frames."""
import numpy as np
import shapely as sh
from vest_tools import Cloth,unit,dot,lift,xyz,pathlen,profile,PI,sweep,ellipse

def mount(o,n,up=(0.,0.,1.)):
    n=unit(np.asarray(n))
    r=unit(np.cross(up,n))
    return np.asarray(o),r,np.cross(n,r),n

def path_frame(o,n,up):
    u=unit(up)
    r=unit(np.cross(u,n))
    return o,r,u,unit(np.cross(r,u))

def place(frame,p):
    o,r,u,n=frame
    return np.asarray(p)@np.vstack((r,u,n))+o

def slider(b,frame,w,h,rad=5.,stock=3.8,bar=True):
    k=b.step(4,2,6,1,1)
    shell=profile(w,h,rad,k)[:-1]
    o,r,u,n=frame
    p=o+shell[:,:1]*r+shell[:,1:]*u
    section=profile(stock*1.26,stock,stock*.43,b.step(2,1,3,1,1))
    sweep(b,p,section,n,loop=True)
    if bar:
        sweep(b,np.stack((o-w*.5*r,o+w*.5*r)),section,n)

def press(b,frame,r,amount=1.5,eye=False):
    """Rolled rivet or hollow grommet, seated into a web or strap."""
    o,xx,yy,nn=frame
    n=b.step(12,8,16,7,6)
    a=np.linspace(0.,PI*2,n+1)
    line=(np.array([[.93,-.35],[1.,0.],[.92,.52],[.69,.86],[.46,.77],
                   [.32,.36],[.30,-.6]]) if eye else
          np.array([[.86,-.25],[1.,.03],[.95,.53],[.71,.83],[.37,.99]]))
    if b.detail in ('mid','far'): line=line[[0,2,-1]]
    x,npz=(line*[r,amount]).T
    arc=np.cos(a)[:,None]*xx+np.sin(a)[:,None]*yy
    p=o+lift(x[:,None])*arc[None,:,:]+lift(npz[:,None])*nn
    uv=xyz(x[:,None]*np.cos(a),x[:,None]*np.sin(a))
    b.grid(p,uv,shade=1.)
    if not eye:
        f=xyz(np.arange(n),np.roll(np.arange(n),-1),np.full(n,n))
        b.append(np.vstack([p[-1,:-1],o+nn*amount]),f,np.vstack([uv[-1,:-1],(0.,0.)]))

def d_ring(w,h,r,corner,arc):
    # Flat webbing bar outside, soft semicircle facing inward.
    x=-w/2
    u=-x-r
    def turn(ox,oy,span,ra):
        a=np.linspace(span[0]*PI,span[1]*PI,arc+1)
        return xyz(ox+ra*np.cos(a),oy+ra*np.sin(a))
    return np.vstack((turn(x+corner,-h*.5+corner,(1.,1.5),corner),
                      turn(u,-h*.5+r,(1.5,2.),r),
                      turn(u,h*.5-r,(0.,.5),r),
                      turn(x+corner,h*.5-corner,(.5,1.),corner)))

def clasp(b,frame):
    # Sand-cast double D. Inset coordinates retain the draw bevel even
    # inside each eye. Caps are constrained triangles around two real holes.
    arc=b.step(6,4,9,3,2)
    o,r,u,n=frame
    def rings(d):
        outer=profile(85.-2*d,60.-2*d,6.5-d,arc)[:-1]
        inside=d_ring(31.+2*d,44.+2*d,14.9+d,3.+d,arc)-[20.4,0.]
        return [outer,inside[::-1],inside*[-1.,1.]]
    if b.detail in ('mid','far'):
        bands=[(0.,-3.),(0.,2.),(1.8,3.5)]
    else:
        bands=[(1.8,-3.),(.25,-2.5),(0.,-1.7),(0.,2.),(.62,3.2),(1.8,3.72)]
    layers=[rings(d) for d,_ in bands]
    for j in range(3):
        rows=[]
        for contours,(_,z) in zip(layers,bands):
            p=contours[j]
            pts=o+p[:,:1]*r+p[:,1:]*u+n*z
            rows.append(np.vstack([pts,pts[0]]))
        b.grid(np.stack(rows))
    for i in (0,-1):
        loops=layers[i]
        geom=sh.Polygon(loops[0],loops[1:])
        result=sh.get_parts(sh.constrained_delaunay_triangles(geom))
        c=sh.get_coordinates(result).reshape(-1,4,2)[:,:3]
        tri=np.arange(len(c)*3).reshape(-1,3)
        rev=np.linalg.det(c[:,:2]-c[:,2:])<0
        tri[rev]=tri[rev,::-1]
        pts=o+c[:,:,:1]*r+c[:,:,1:]*u+n*bands[i][1]
        b.append(pts,tri,c,reverse=i==0)

def hem(b,p,n,size=.58,closed=False,ref='.'):
    count=b.step(5,4,7,3,3)
    sweep(b,p,ellipse(count)*size,n,loop=closed,caps=False)

def stitch(b,p,n,size=.43,pitch=5.6):
    # Real thread enters the canvas at either end. Only cut at useful scales.
    if b.detail not in ('study','master'):
        return
    if np.ndim(n)==1: n=np.broadcast_to(n,p.shape)
    d=pathlen(p)
    if d[-1]<pitch: return
    count=max(1,int(d[-1]/pitch))
    t=(np.arange(count)[:,None]+np.array([.073,.27,.75,.925]))*d[-1]/count
    def at(p):
        return np.stack([np.interp(t,d,row) for row in p.T],axis=-1)
    sample=at(p)
    guide=unit(at(n).mean(axis=1,keepdims=True))
    tangent=unit(sample[:,-1:]-sample[:,:1])
    side=unit(np.cross(guide,tangent))
    up=unit(np.cross(tangent,side))
    path=sample[:,:1]+(sample[:,-1:]-sample[:,:1])*((t-t[:,0:1])/(t[:,-1:]-t[:,0:1]))[:,:,None]
    lift0=(np.array([-.63,.36,.38,-.57])*size)[:,None]
    cross=ellipse(5)*size
    v=(path+lift0*up)[:,:,None,:]+cross[None,None,:,:1]*side[:,:,None,:]+cross[None,None,:,1:]*up[:,:,None,:]
    # A bar tack sews through the strap, never through a parallel thread.
    # Sink a crossing stitch into the seam allowance rather than piling
    # visible strands through each other. Follow the local material normal.
    if not hasattr(b,'stitches'): b.stitches=[]
    guide_points=path+lift0*up
    probe=guide_points[:,:-1,None,:]+np.linspace(0.,1.,10)[None,None,:,None]*np.diff(guide_points,axis=1)[:,:,None,:]
    probe=probe.reshape(count,-1,3)
    if b.stitches:
        adj=np.vstack(b.stitches)
        a=probe.min(axis=(0,1))-2.1
        c=probe.max(axis=(0,1))+2.1
        nearby=adj[np.all((adj>=a)&(adj<=c),axis=1)]
        if len(nearby):
            from scipy.spatial import cKDTree
            tree=cKDTree(nearby)
            for _ in range(5):
                gap=tree.query(probe,distance_upper_bound=size*2.34)[0].min(axis=1)
                touch=np.isfinite(gap)
                if not np.any(touch): break
                off=size*2.45*up[touch].reshape(-1,1,3)
                probe[touch]-=off
                v[touch]-=off[:,None,:,:]
    b.stitches.append(probe.reshape(-1,3))
    # Curved segments are independent, each triangle indexed once.
    from vest_tools import grid
    f=grid(v.shape[1],v.shape[2])
    ind=f[None]+np.arange(count)[:,None,None]*(v.shape[1]*v.shape[2])
    uv=xyz(np.linspace(0,2*PI*size,len(cross))[None,None,:],t[:,:,None])
    b.append(v,ind,uv)
