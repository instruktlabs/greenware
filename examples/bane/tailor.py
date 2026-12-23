"""Post-reduction physical charts for the sewn canvas. All sewn pieces retain their
source indices, tangent orientation, skin weights and color channels.
"""
from dataclasses import replace
from zlib import crc32
import numpy as np
import shapely as sh
from scipy.sparse import csr_array
from scipy.sparse.csgraph import connected_components

from sewn import ClothMap


def cuts(q):
    """Recover each material cut and its millimetre coordinates after simplification."""
    a,b,c=q.faces.T
    chart=csr_array((np.ones(3*len(a)),(np.r_[a,b,c],np.r_[b,c,a])),shape=(len(q.vertices),)*2)
    count,labels=connected_components(chart,directed=False)
    shift=np.random.default_rng(crc32(q.key.encode())).uniform(.02,.98,2)
    mm=(q.uv-shift)*128.
    for i in range(count):
        ids=np.flatnonzero(labels==i)
        if len(ids)<3:continue
        yield ids,mm[ids],mm[q.faces[labels[a]==i]]


def panel(rings):
    # Boundary edges have no opposing mate. The faces directly encode the physical
    # pattern, including the concave notches above the side releases.
    lines=np.stack((rings,np.roll(rings,1,axis=1)),axis=2).reshape(-1,2,2)
    order=(lines[:,0,0]>lines[:,1,0])|((lines[:,0,0]==lines[:,1,0])&(lines[:,0,1]>lines[:,1,1]))
    lines[order]=lines[order,::-1]
    values,counts=np.unique(lines,axis=0,return_counts=True)
    loops=sh.get_parts(sh.polygonize(sh.linestrings(values[counts==1])))
    hull=max(loops,key=lambda p:p.area)
    if not hull.is_valid or hull.area<2000.:raise ValueError('Dropped vest panel')
    return hull


def recipe(channels):
    rgb,n,orm=channels
    return dict(base_color='#ffffff',roughness=1.,metallic=0.,base_map=rgb,
        normal_map=n,mr_map=orm,occlusion_map=orm,normal_scale=.93,occlusion_strength=.82)


class Book:
    # Keep overdraw for padding on the sheet itself. The packer will add
    # matching gutters outside it before joining to the original canvas strips.
    shape=(1024,2304)
    def __init__(self):
        self.channels=tuple(np.empty((*self.shape,3),np.uint8) for _ in range(3))
        for a,value in zip(self.channels,[(111,95,76),(128,128,255),(247,175,0)]):a[:]=value
        self.chart={}
        self.stats={}

    def block(self,key,rect,size,kind,*,repeat=False,seed=1,density=None):
        l,t,r,b=rect
        shape=(b-t,r-l)
        w,h=size
        if density is None:
            density=(b-t)/h if repeat else min((r-l-42)/w,(b-t-44)/h)
        pad=np.array([(r-l-w*density)*.5,0. if repeat else (b-t-h*density)*.5])
        if pad[0]<13. or (not repeat and pad[1]<13.):raise ValueError((key,pad))
        self.chart[key]=(np.array([l,t])+pad,density)
        self.stats[key]=dict(bounds=rect,mm=(w,h),pixels_per_mm=density,margin=pad.tolist())
        return ClothMap(shape,density,seed,-pad/density,h if repeat else 0)

    def stamp(self,key,surface,kind):
        l,t,r,b=self.stats[key]['bounds']
        for channel,data in zip(self.channels,surface.finish(kind)):channel[t:b,l:r]=data

    def map(self,key,mm):
        origin,scale=self.chart[key]
        return (mm*scale+origin)/self.shape[::-1]

    def pads(self,q):
        specs=[
            ('shield',(640,0,1280,544)),('back',(0,0,640,832)),
            ('wedge',(640,544,960,1024)),('flank',(960,544,1280,1024)),
            ('cinch',(1280,0,1536,448))]
        shapes=[]
        out=np.zeros_like(q.uv)
        used=0
        for ids,mm,rings in cuts(q):
            if mm[:,1].min()<1000:
                # A hidden 1.75 mm turned undercut, welded to the edge and shaded.
                # Place the return over unembroidered, matching guard cloth.
                out[ids]=(mm*[.50,2.]+[32.,921.])/self.shape[::-1]
                continue
            index=used if used<5 else used-3
            name,rect=specs[index]
            if index==used:
                hull=panel(rings)
                lo,hi=np.reshape(hull.bounds,(2,2))
                shapes.append(lo)
                local=sh.transform(hull,lambda xy:xy-lo)
                surf=self.block(name,rect,hi-lo,'duck',seed=13+index)
                surf.patch(local)
                self.stamp(name,surf,'duck')
            # Paired shoulder and side pads are cut on the same pattern. The
            # separately generated temperature and wear tint stays on the mesh.
            out[ids]=self.map(name,mm-shapes[index])
            used+=1
        if used!=8:raise ValueError('Check the carrier panel layout')
        # A collapse on a curved insert can leave three perfectly collinear
        # pattern points. Condition only those, to the side originally sampled
        # by the float32 source chart, before applying the packed affine map.
        xy=out*self.shape[::-1]
        corners=xy[q.faces]
        area=np.linalg.det(corners[:,1:]-corners[:,:1])
        for face in q.faces[abs(area)<1.e-7]:
            idx=np.argmax(np.linalg.norm(xy[face]-xy[np.roll(face,-1)],axis=1))
            i,j,k=np.roll(face,-idx)
            a,b,c=q.uv[[i,j,k]].astype('f4').astype('f8')
            sign=np.sign(np.linalg.det([b-a,c-a]))
            if sign:
                dx,dy=xy[j]-xy[i]
                xy[k]+=sign*.012*np.array([-dy,dx])/np.hypot(dx,dy)
        return replace(q,uv=xy/self.shape[::-1],material='webbing')

    def tapes(self):
        surf=self.block('web',(1536,0,1792,1024),(69.,320.),'web',repeat=True,seed=70)
        surf.strap(320.,.68,32.9)
        self.stamp('web',surf,'web')
        surf=self.block('yoke',(1792,0,2048,1024),(75.3,386.),'web',seed=148)
        surf.strap(386.,.68,35.55,close=True,cross=True)
        self.stamp('yoke',surf,'web')
        surf=self.block('tail',(2048,0,2304,1024),(62.58,268.),'tail',seed=52)
        surf.strap(268.,.72,29.55,close=True)
        self.stamp('tail',surf,'tail')
        surf=self.block('loop',(1280,448,1536,768),(37.7,60.),'web',seed=912)
        surf.strap(60.,.58,17.38,inset=2.44)
        self.stamp('loop',surf,'web')
        surf=self.block('cap',(0,832,640,1024),(139.,37.),'web',seed=726)
        self.stamp('cap',surf,'web')
        surf=self.block('return',(1280,768,1536,1024),(70.,34.),'roll',seed=97)
        surf.strap(34.,.7,33.25,inset=2.24)
        self.stamp('return',surf,'roll')

    def tape(self,q):
        out=np.zeros_like(q.uv)
        for j,(ids,mm,rings) in enumerate(cuts(q)):
            u,v=mm.T
            w,h=mm.max(axis=0)
            # The rounded top starts at u=0 and faces out. The backing accounts
            # for the second half of the circumference. Keep this transform affine.
            if h<12 or v.min()<-1.e-4:
                uv=self.map('cap',mm+[68.,18.])
            elif q.key=='belt_webbing' and h<90:
                uv=self.map('loop',mm*[37.7/w,60./h])
            elif q.key=='harness_tails':
                uv=self.map('tail',mm*[62.58/w,268./h])
            elif q.key=='harness_yoke':
                uv=self.map('yoke',mm*[75.3/w,386./h])
            elif q.key=='harness_loops':
                uv=self.map('loop',mm*[37.7/w,60./h])
            elif q.key=='harness_lower':
                uv=self.map('return',mm*[70./w,34./h])
            else:
                phase=(crc32(f'{q.key}_{j}'.encode())%301)
                uv=self.map('web',mm*[69./w,1.]+[0.,phase])
            out[ids]=uv
        return replace(q,uv=out,material='webbing')


def cut(parts,library,mobile_maps):
    book=Book()
    book.tapes()
    out=[]
    for q in parts:
        if q.key=='vest_inserts':
            q=book.pads(q)
        elif q.material=='webbing' or q.key in ('harness_tails','harness_lower'):
            q=book.tape(q)
        elif q.material in ('binding','red'):
            uv=q.uv.copy()
            uv[:,0]-=uv[:,0].min()
            if q.key=='vest_tape':
                for ids,mm,rings in cuts(q):
                    u,v=mm.T
                    # Align the binding locally along U, matching the two
                    # arms, collar and lower return despite their widths.
                    uv[ids,0]=u/u.max()*(35./128.)
                    uv[ids,1]=v/v.max()*max(1,round(v.max()/128.))
            elif q.material=='binding':
                uv[:,0]+=38./128.
            q=replace(q,uv=uv)
        out.append(q)
    swatches=library.copy()
    swatches['webbing']=recipe(book.channels)
    surf=ClothMap((512,512),4.,139,repeat=128.)
    surf.strap(128.,10.72,24.28,inset=2.25,pitch=4.55)
    swatches['binding']=recipe(surf.finish('roll'))
    for m in ('lining','red'):
        if m in swatches:swatches[m]=mobile_maps('canvas',swatches[m])
    return out,swatches,book.stats


def plan(atlas,parts,library,profile):
    """Retain all other material pages, including any coincident lining swatch."""
    import figure_rig
    ordinary=[]
    garment=[]
    for q in parts:
        slot=figure_rig.slot(q)
        if atlas.group(slot,q.material,profile)=='canvas':
            garment.append(q)
        else:ordinary.append((slot,q))
    result,tables,report=atlas.plan(ordinary,library,profile)
    if not garment:return result,tables,report  # no vest, belt or straps in this build
    garment,palette,stats=cut(garment,library,atlas.mobile_maps)
    from greenware.geom import StripPatch,pack_strips
    source={m:palette[m] for m in sorted({q.material for q in garment})}
    channels,periods,kw=atlas.expand(source)
    batch={q.key:StripPatch(q.material,q.uv,q.faces,q.vertices,q.normals) for q in garment}
    # No wrap cuts needed in the dedicated sewing chart. Keep spare room
    # around the carrier and reserve a smaller overlap on the hidden lining.
    layout=pack_strips(batch,periods,axis='u',padding=32,alignment=64,
                       extra={'vest':64,'lining':32},seam='tangent')
    kw.update(base_map=layout.paint(channels['base']),mr_map=layout.paint(channels['orm']),
              normal_map=layout.paint(channels['normal']))
    kw['occlusion_map']=kw['mr_map']
    result['canvas']=kw
    for key,item in layout.patches.items():
        tables[key]=('canvas',item.source_vertices,item.indices,item.uv0)
    report['canvas']=dict(shape=kw['base_map'].shape,safe_mip=layout.safe_mip,
                          cuts={name:vars(r) for name,r in layout.regions.items()})
    report['sewn']=stats
    return result,tables,report

