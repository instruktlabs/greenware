"""Padded inserts, breastplate darts and the separate rear quilt.

A pattern plane in mm is inset and triangulated, then bent into the drape.
A folded seam runs around the depressed outer bead of each pad.
"""
import numpy as np
import shapely as sh
from scipy.spatial import Delaunay
from vest_tools import Cloth,shape,xyz,dot,g,ease,lift,ellipse,sweep,PI
from vest import face,drape

def boundary(outline,r,step,arcs):
    hull=sh.Polygon(outline).buffer(-r,quad_segs=arcs).buffer(r,quad_segs=arcs)
    hull=sh.orient_polygons(hull.buffer(r*.83,quad_segs=arcs).buffer(-r*.83,quad_segs=arcs).simplify(.21))
    return hull

def perimeter(hull,step):
    p=np.array(hull.exterior.coords[:-1])
    d=np.roll(p,-1,axis=0)-p
    m=np.ceil(np.linalg.norm(d,axis=1)/step).astype(int)
    return np.vstack([a+b*np.linspace(0.,1.,c,endpoint=False)[:,None] for a,b,c in zip(p,d,m) if c])

def pad(b,trim,outline,mapper,reverse,depth,radius,kind,phase=0.):
    step=b.step(9.5,14.,5.9,24.,31.)
    arc=b.step(4,3,6,2,1)
    hull=boundary(outline,radius,step,arc)
    edge=perimeter(hull,step)
    xmin,zmin,xmax,zmax=hull.bounds
    a,z=np.meshgrid(np.arange(xmin+.34*step,xmax,step),np.arange(zmin+.21*step,zmax,step*.86))
    a[::2,:]+=step/2.
    near= b.step(3.3,4.2,2.9,5.7,6.2)
    ring=hull.buffer(-near,quad_segs=arc)
    rows=perimeter(ring.simplify(.32),step)
    inside=sh.contains_xy(ring.buffer(-step*.51),a,z)
    points=[edge,rows,xyz(a[inside],z[inside])]
    # A second return defines the seam valley. No duplicate loop when the
    # projected size is small enough for the bead alone to describe it.
    if b.detail in ('master','study'):
        lip=hull.buffer(-near*.37,quad_segs=arc)
        points.append(perimeter(lip.simplify(.28),step))
    q=np.vstack(points)
    f=Delaunay(q).simplices
    # In a concave pattern Qhull can include an exactly collinear
    # chord of the boundary. It would become a foldover after bending.
    edge_a,edge_b,origin=np.moveaxis(q[f],1,0)
    areas=np.linalg.det(np.stack([edge_a-origin,edge_b-origin],axis=1))
    f=f[areas>1.e-6]
    mid=q[f].mean(axis=1)
    f=f[sh.contains_xy(hull,*mid.T)]
    dist=sh.distance(sh.points(q),hull.boundary)
    u,z=q.T
    t=ease(dist/near)
    puff=depth*(.56+.44*ease(dist/23))
    # Drawn canvas traps very shallow pressure ridges beside each seam.
    relief=.2+t*puff+.8*np.sin(u/33+phase)*np.cos((z-1290)/29)*t
    if kind=='front':
        relief+=t*(.74*g(z,1218+u*.043,5)*g(abs(u),48,24)+.61*g(z,1392-u*.24,12))
        relief-=t*1.25*g(z,1360,15)*g(abs(u),67,21)
    if kind=='rear':
        relief+=t*(1.3*g(u,97+.14*(z-1425),12)*g(z,1441,49)
            - 1.6*g(z,1362+.22*u,13)*g(abs(u),92,36)
            + 1.1*np.sin(.091*u+.027*z)*g(z,1212,47)
            + 1.5*g(z,1479-.12*u,12))
    if kind=='side':
        relief+=1.3*t*np.sin(z/8.+phase)*g(z,1244.,31)
    pos,n=mapper(u,z,relief)
    shade=.66+.34*ease((dist+.5)/near)
    b.append(pos,f,q,shade,reverse=reverse)
    if b.detail!='far':
        # Welt follows the exact edge and meets the outer fabric at the fold.
        line=pos[:len(edge)]
        norm=n[:len(edge)]
        section=ellipse(b.step(7,5,10,4,3)) * [1.8,1.42]
        sweep(trim,line+.9*norm,section,norm,loop=True,shade=.83)
    # Return the cut sidewall into the carrier fabric, behind the welt.
    if b.detail in ('master','study','game'):
        e=np.vstack((edge,edge[0]))
        p=mapper(e[:,0],e[:,1],.2)[0]
        i=mapper(e[:,0],e[:,1],-1.55)[0]
        b.grid(np.stack((i,p)),shade=.62,reverse=reverse)

def panels(detail):
    b=Cloth(detail,'vest_inserts','pads','vest')
    trim=Cloth(detail,'vest_welts','pad_trims','binding')
    front=[(-79,1205),(79,1205),(135,1266),(136,1375),(72,1411),
           (45,1429),(0,1433),(-45,1429),(-72,1411),(-136,1375),(-135,1266)]
    rear=[(-103,1197),(103,1197),(139,1321),(145,1376),(133,1431),(130,1524),
          (74,1540),(-74,1540),(-130,1524),(-133,1431),(-145,1376),(-139,1321)]
    pad(b,trim,front,lambda x,z,d:face(x,z,False,d,True),False,9.5,12.,'front')
    pad(b,trim,rear,lambda x,z,d:face(x,z,True,d,True),True,5.2,14.,'rear')
    for side in (1,-1):
        upper=[(41,1456),(137,1405),(132,1517),(90,1533)]
        pad(b,trim,upper,lambda x,z,d:face(x*side,z,False,d,True),side<0,10.,8.,'shoulder',side)
        # Arc length about the rib wall, measured out from the front centre.
        lateral=[(173,1199),(258,1211),(257,1283),(191,1323),(151,1355),
                 (152,1261),(185,1227)]
        pad(b,trim,lateral,lambda u,z,d:drape(side*u/188.,z,False,d,True),
            side<0,7.7,8.,'side',side)
        cinch=[(173,1201),(272,1192),(278,1324),(210,1331),(166,1365)]
        pad(b,trim,cinch,lambda u,z,d:drape(side*u/188.,z,True,d,True),
            side>0,5.7,10.,'side',-side)
    return [b.part(weld=False)]+([trim.part()] if trim.count else [])
