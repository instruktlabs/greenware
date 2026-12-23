"""Adaptive scalp chart with explicitly laid out rings around mobile landmarks."""
from dataclasses import dataclass
import numpy as np
from scipy.spatial import Delaunay
from frame import DETAIL, seam
from portrait_planes import ARC, POLE, R, skull, ramp
from surface import Part


@dataclass(frozen=True)
class Density:
    step: float
    face: float
    nose: float
    eye: int
    ear: int
    mouth: int
    ball: int
    rings: int


LEVELS = dict(zip(DETAIL, (
    Density(3.65,1.51,.72,88,76,104,56,2),
    Density(5.5,2.37,1.16,52,44,64,36,1),
    Density(1.45,.68,.34,164,140,208,104,4),
    Density(8.6,4.04,1.95,32,28,40,24,0),
    Density(14.7,6.85,3.68,20,16,24,14,-1),
), strict=True))


def unit(a):
    return a/np.maximum(np.linalg.norm(a,axis=-1,keepdims=True),1e-15)


def normals(vertices, faces, smooth=()):
    """Angle weighting keeps irregular meridian samples from pulling on the cut."""
    a,b,c = vertices[faces].transpose(1,0,2)
    n = unit(np.cross(b-a, c-a))
    out = np.zeros_like(vertices)
    for i in range(3):
        weight = np.arccos(np.clip((unit(b-a)*unit(c-a)).sum(axis=1),-1.,1.))
        np.add.at(out, faces[:,i], weight[:,None]*n)
        a,b,c = b,c,a
    for l,r in smooth:
        out[l] = out[r] = out[l]+out[r]
    return unit(out)


def bands(idx, flip=False, wrap=True):
    """CCW ring edges. Advancing one row moves towards a hole's centre."""
    a,b = idx[:-1],idx[1:]
    c,d = np.roll(a,-1,axis=1),np.roll(b,-1,axis=1)
    f = np.stack((a,c,b,c,d,b),axis=-1)
    if not wrap:
        f = f[:,:-1]
    f = f.reshape(-1,3)
    return f[:,::-1] if flip else f


def angles(n):
    return np.arange(n)*2*np.pi/n


def _sample_chart(size, seam_n):
    # A nested triangular lattice places density at the central features,
    # preserves the original seam count and removes crowding on the crown.
    layers = [(ARC,1604.,1868.,size.step), (90.,1625.,1820.,size.face),
              (30.,1698.,1743.,size.nose)]
    if size.rings>0:
        layers.append((72.,1746.,1818.,{1:2.18,2:1.13,4:.51}[size.rings]))
    rows = [np.column_stack((np.linspace(-ARC,ARC,seam_n+1),np.full(seam_n+1,1604.)))]
    cuts = []
    n0 = len(rows[0])
    # Keep the neckline and its exported correspondence. Increase density
    # only in a narrow strip straddling the existing posterior UV seam.
    back_step = {4:.65,2:1.08,1:1.62,0:2.82,-1:4.6}[size.rings]
    back_low,back_high,back_width = 1604.+.55*size.step,1713.,14.
    for depth,(w,lo,hi,d) in enumerate(layers):
        if depth == 0:
            cuts.append((0,seam_n))
            # The last few crown rows are approximately equally spaced along
            # the dome rather than in height. The cap itself has one pole.
            stop = 1825.
            s = np.linspace(lo,stop,round((stop-lo)/(.87*d))+1)[1:]
            r = np.linspace(np.sqrt(1868-stop),0,max(5,round(82./d)+1))[1:-1]
            stations = np.r_[s,1868.-r*r]
        else:
            stations = np.linspace(lo,hi,round((hi-lo)/(.87*d))+1)
        for k,z in enumerate(stations):
            scale = max(.03, min(1.,np.sqrt((1868.-z)/50.)))
            n = max(9,round((2*w/d)*scale))
            row = np.linspace(-w,w,n+1)
            row[1:-1] += (2*w/n)*(.21 if k%2 else -.21)
            if depth<2 and z<1821.:
                for inner,low,high,_ in layers[depth+1:]:
                    if low-.53*d<z<high+.53*d:
                        row = row[np.abs(row)>inner+.53*d]
            if depth == 0:
                if back_low-.55*d<z<back_high+.55*d:
                    row = row[np.abs(row)<ARC-back_width-.58*d]
                else:
                    cuts.append((n0,n0+len(row)-1))
                top = np.arange(n0,n0+len(row))
            n0 += len(row)
            rows.append(np.column_stack((row,np.full(len(row),z))))
    stations = np.linspace(back_low,back_high,round((back_high-back_low)/(.87*back_step))+1)
    for i,z in enumerate(stations):
        span = np.linspace(0.,back_width,round(back_width/back_step)+1)
        span[1:-1] += back_step*(.14 if i%2 else -.14)
        row = np.r_[-ARC+span,ARC-span[::-1]]
        cuts.append((n0,n0+len(row)-1))
        n0 += len(row)
        rows.append(np.column_stack((row,np.full(len(row),z))))
    return np.concatenate(rows), np.array(cuts), top


def _dome(uv,cuts):
    """Walk adjacent parallels by angle as their circumferences shrink.

    Triangulating a latitude chart directly at the pole can connect a
    vertex to another five rows away. Keep those rows as explicit bands.
    """
    rings = cuts[uv[cuts[:,0],1]>=1821.]
    extra = []
    for (i,imax),(j,jmax) in zip(rings,rings[1:]):
        while i<imax or j<jmax:
            if j==jmax or (i<imax and uv[i,0]+uv[i+1,0] < uv[j,0]+uv[j+1,0]):
                extra.append((i,i+1,j))
                i += 1
            else:
                extra.append((i,j+1,j))
                j += 1
    ids = np.r_[0:rings[0,1]+1,rings[-1,1]+1:len(uv)]
    return np.vstack((ids[Delaunay(uv[ids]).simplices],extra))


class Skin:
    """The five voids are stitched to the original boundary indices.

    Their interior strips are ordered by increasing chart angle. Even the
    ear's rear surface is continuous into the head. A duplicated UV cut at
    the nape has common normals and positions on both sides.
    """
    def __init__(self,detail):
        self.detail = detail
        self.size = s = LEVELS[detail]
        contact = seam("neck",detail)
        n = len(contact)
        uv,cuts,top = _sample_chart(s,n)
        sites = {
            "left_lid": (39.8,1757.5,28.3,20.2,s.eye),
            "right_lid": (-39.8,1757.5,28.3,20.2,s.eye),
            "lips": (0.,1678.8,47.,19.0,s.mouth),
            "left_ear": (143.,1735.,11.2,23.,s.ear),
            "right_ear": (-143.,1735.,11.2,23.,s.ear),
            "left_naris": (11.45,1706.2,5.2,1.96,max(10,s.eye//2)),
            "right_naris": (-11.45,1706.2,5.2,1.96,max(10,s.eye//2)),
        }
        keep = np.ones(len(uv),bool)
        for u,z,w,h,m in sites.values():
            margin = .62*(s.nose if h<2 else s.face if abs(u)<100 else s.step)
            keep &= ((uv[:,0]-u)/(w+margin))**2+((uv[:,1]-z)/(h+margin))**2>1.
        ix = keep.cumsum()-1
        self.cuts = ix[cuts].T
        top = ix[top]
        chart = [uv[keep]]
        self.loops = {}
        for key,(u,z,w,h,m) in sites.items():
            start = sum(map(len,chart))
            a = angles(m)
            chart.append(np.column_stack((u+w*np.cos(a), z+h*np.sin(a))))
            self.loops[key] = np.arange(start,start+m)
        uv = np.concatenate(chart)
        pts = skull(*uv.T)
        pts[:n+1] = contact[(np.arange(n+1)-n//2)%n]
        pts[self.cuts[1]] = pts[self.cuts[0]]
        f = _dome(uv,ix[cuts])
        group = np.zeros(len(uv),int)
        for tag,indices in enumerate(self.loops.values(),1):
            group[indices] = tag
        tags = group[f]
        f = f[(tags[:,0]==0) | np.any(tags!=tags[:,0:1],axis=1)]
        # All openings must have the exact sampled cycle before stitching.
        for indices in self.loops.values():
            choose = np.isin(f,indices)
            border = choose.sum(axis=1)==2
            edges = f[choose & border[:,None]].reshape(-1,2)
            diffs = np.abs(edges[:,1]-edges[:,0])
            if len(edges)!=len(indices) or not np.all((diffs==1)|(diffs==len(indices)-1)):
                raise ValueError(f"Bad facial chart boundary {indices[0]}")
        apex = len(uv)
        # Along increasing u the top ring turns CCW around Z.
        cap = np.stack((top[:-1],top[1:],np.full(len(top)-1,apex)),axis=1)
        self.verts = [np.vstack((pts,POLE))]
        self.uv = [np.vstack((uv,[0.,1868.]))]
        self.tint = [np.ones_like(self.verts[0])]
        self.faces = [f,cap]
        self.n = n

    def rim(self,key):
        ids = self.loops[key]
        return self.verts[0][ids],self.uv[0][ids]

    def stitch(self,key,xyz,chart,tint=None):
        outer = self.loops[key]
        xyz = np.asarray(xyz).reshape(-1,3)
        start = sum(map(len,self.verts))
        idx = np.arange(start,start+len(xyz)).reshape(-1,len(outer))
        self.verts.append(xyz)
        self.uv.append(np.asarray(chart).reshape(-1,2))
        self.tint.append(np.ones_like(xyz) if tint is None else np.asarray(tint).reshape(-1,3))
        self.faces.append(bands(np.vstack((outer,idx))))
        return idx[-1]

    def pole(self,ids,point,uv,color=(1.,1.,1.)):
        end = sum(map(len,self.verts))
        self.faces.append(np.stack((ids,np.roll(ids,-1),np.full(len(ids),end)),axis=1))
        self.verts.append(np.array(point,float).reshape(1,3))
        self.uv.append(np.array(uv,float).reshape(1,2))
        self.tint.append(np.array(color,float).reshape(1,3))

    def finish(self):
        v,f = np.concatenate(self.verts),np.concatenate(self.faces)
        uv = np.concatenate(self.uv)
        nn = normals(v,f,(self.cuts,))
        crown = (v[:,2]>1822.) & (v[:,2]<1868.)
        u,z = uv[crown].T
        du = skull(u+.01,z)-skull(u-.01,z)
        dz = skull(u,z+.004)-skull(u,z-.004)
        mix = ramp(z,1822.,1840.)[:,None]
        nn[crown] = unit(nn[crown]*(1.-mix)+mix*unit(np.cross(du,dz)))
        nn[v[:,2]==1868.] = [0.,0.,1.]
        n = self.n
        # The derivative of the common seam, evaluated analytically on
        # both sides, is shared with the upper neck of the torso program.
        a = (np.arange(n+1)-n//2)*2*np.pi/n
        da = np.stack((80*np.cos(a),76*np.sin(a),a*0),axis=1)
        dz = np.stack((-.12*np.sin(a),-.2+.08*np.cos(a),a*0+1.),axis=1)
        nn[:n+1] = unit(np.cross(da,dz))
        ahead = ramp(-v[:,1],70,158)
        w = ramp(v[:,2],1607,1698.-56.*ahead)
        # The underside of the mandible follows the cranium during flexion.
        # Carry the projecting chin over the rigid guard's turned lower lip.
        chin = ramp(-v[:,1],122.,151.)*ramp(v[:,2],1613.,1630.)
        w += (1.-w)*chin
        weights = {"neck":1.-w,"head":w}
        uv = (uv-[ -ARC,1604.])/[2*ARC,264.]
        return Part("face_skin","face","skin",v,f,uv,nn,
                    np.concatenate(self.tint),weights=weights)
