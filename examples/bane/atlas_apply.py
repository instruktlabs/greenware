"""Which finishes share an atlas, and how their repeating strips are packed."""
from collections import defaultdict
from dataclasses import replace
import numpy as np
from greenware.geom import StripPatch,pack_strips


def group(slot,material,profile):
    if material in ('skin','face_skin'):return material
    if material in ('brow','lash','tear'):return 'lashes'
    if material in ('iris','sclera','pupil'):return 'gaze'
    if slot in ('work_boots','cargo') and material in ('dark','rubber','metal','blacksteel'):
        return 'clasp' if profile=='high' else 'tread'
    if slot=='work_boots':return 'tread'
    if material in ('metal','blacksteel','steel','dark','rubber','enamel','crown'):return 'hardware'
    if slot=='field_vest':return 'gauntlet' if material in ('hide','leather') else 'canvas'
    if slot=='wrist_guard':return 'gauntlet'
    if slot in (None,'figure','cargo'):return 'cloth'
    raise ValueError(slot)


def expand(recipes):
    """Convert untextured swatches and prepare ORM channels at existing gains."""
    strength=max((p.get('occlusion_strength',0.) for p in recipes.values()),default=0.)
    scale=min((p['normal_scale'] for p in recipes.values() if 'normal_map' in p),default=None)
    metallic=float(any(p['metallic']>0 for p in recipes.values()))
    channels=defaultdict(dict)
    def byte(x):return np.clip(np.rint(x),0,255).astype(np.uint8)
    for name,kw in recipes.items():
        if 'base_map' not in kw:
            base=np.frombuffer(bytes.fromhex(kw['base_color'][1:]),np.uint8).reshape(1,1,3)
            orm=byte([255,255*kw['roughness'],255*kw['metallic']]).reshape(1,1,3)
            normal=np.array([[[128,128,255]]],np.uint8)
        else:
            if kw['base_color']!='#ffffff' or kw['roughness']!=1:raise ValueError(name)
            base=kw['base_map']
            orm=kw['mr_map'].copy()
            if kw['metallic']!=metallic:orm[...,2]=byte(orm[...,2]*kw['metallic']/metallic)
            if 'occlusion_map' in kw:
                if not np.array_equal(kw['occlusion_map'],kw['mr_map']):raise ValueError(name)
                gain=kw['occlusion_strength']/strength
                if gain!=1:orm[...,0]=byte(255.-(255.-orm[...,0])*gain)
            normal=kw.get('normal_map')
            if normal is not None and kw['normal_scale']!=scale:
                normal=normal.copy()
                normal[...,2]=byte((normal[...,2].astype(float)-127.5)*scale/kw['normal_scale']+127.5)
        channels['base'][name]=base
        channels['orm'][name]=orm
        if scale is not None:channels['normal'][name]=normal
    periods={k:v.shape[:2][::-1] for k,v in channels['base'].items()}
    kw=dict(base_color='#ffffff',metallic=metallic,roughness=1.)
    if strength:kw['occlusion_strength']=strength
    if scale is not None:kw['normal_scale']=scale
    return channels,periods,kw


def settings(name,profile):
    axis='v' if name in ('hardware','cloth') else 'u'
    extra={
         'canvas':{'webbing':64,'lining':96,'vest':64},
         'gauntlet':{'hide':32,'leather':96,'bracer':32},
         'hardware':{'steel':32},
         'tread':{'boot':96,'sole':32},
         'clasp':{'rubber':64},
    }.get(name,{})
    if name=='tread' and profile!='high':extra['rubber']=64
    return dict(axis=axis,padding=96 if name=='gaze' else 32,alignment=64,
                extra=extra,seam='tangent')


def plan(groups,library,profile='high'):
    pages=defaultdict(list)
    recipes={}
    tables={}
    report={}
    for slot,q in groups:
        name=group(slot,q.material,profile)
        if name==q.material:recipes[name]=library[name]
        else:pages[name].append(q)
    for name,batch in sorted(pages.items()):
        swatches={m:library[m] for m in sorted({q.material for q in batch})}
        channels,periods,kw=expand(swatches)
        patches={}
        for q in batch:
            uv=q.uv if 'base_map' in swatches[q.material] else np.zeros_like(q.uv)
            xyz=q.vertices if hasattr(q,'vertices') else q.positions
            patches[q.key]=StripPatch(q.material,uv,q.faces,xyz,q.normals)
        opts=settings(name,profile)
        layout=pack_strips(patches,periods,**opts)
        recipes[name]=kw
        kw.update(base_map=layout.paint(channels['base']),mr_map=layout.paint(channels['orm']))
        if 'normal' in channels:kw['normal_map']=layout.paint(channels['normal'])
        if 'occlusion_strength' in kw:kw['occlusion_map']=kw['mr_map']
        axis=int(layout.axis=='v')
        runs={m:dict(start=r.start,offset=r.phase,span=r.span,period=r.period[axis],cuts=0,
                     transverse=r.period[1-axis],duplicates=0,safe_mip=r.safe_mip)
              for m,r in layout.regions.items()}
        for q in batch:
            patch=layout.patches[q.key]
            tables[q.key]=(name,patch.source_vertices,patch.indices,patch.uv0)
            runs[q.material]['duplicates']+=len(patch.source_vertices)-len(np.unique(q.faces))
        report[name]=dict(shape=kw['base_map'].shape,axis=axis,scale=kw.get('normal_scale'),
                          strength=kw.get('occlusion_strength'),bleed=layout.padding,
                          unit=opts['alignment'],safe_mip=layout.safe_mip,runs=runs)
    return recipes,tables,report


def transfer(q,target,src,g,uv,bones):
    def take(x):return None if x is None else x[src]
    normals=q.normals
    if normals is None and (len(src)!=len(q.vertices) or np.any(src!=np.arange(len(src)))):
        from greenware.draw.freeform import compute_normals_with_map
        from figure_rig import owner
        b=bones[owner(q)]
        local=((q.vertices-b.origin)@b.axes*.001).astype('f4')
        normals=compute_normals_with_map(local,q.faces)[1]@b.axes.T
    result=replace(q,vertices=take(q.vertices),faces=g,normals=take(normals),uv=uv,
                   colors=take(q.colors),material=target,weights={k:take(w) for k,w in q.weights.items()})
    for field in ('chart_mm','wear'):
        a=getattr(q,field,None)
        if isinstance(a,np.ndarray) and len(a)==len(q.vertices):setattr(result,field,take(a))
    return result


def _average(a):
    """Average one registered texel block. The aligned boundaries never mix source tiles."""
    return (a[::2,::2]+a[::2,1::2]+a[1::2,::2]+a[1::2,1::2])*.25


def mobile_maps(name,kw):
    """Half-size material pages. Preserve the full face, body skin, lashes and iris color."""
    if name in ('face_skin','skin','lashes'):return kw
    result=kw.copy()
    def byte(a):return np.clip(np.rint(a*255.),0,255).astype(np.uint8)
    if name!='gaze':
        rgb=kw['base_map'].astype('f4')/255.
        avg=_average(np.where(rgb>.04045,((rgb+.055)/1.055)**2.4,rgb/12.92))
        result['base_map']=byte(np.where(avg>.0031308,1.055*avg**(1/2.4)-.055,12.92*avg))
    result['mr_map']=byte(_average(kw['mr_map'].astype('f4')/255.))
    if 'occlusion_map' in kw:result['occlusion_map']=result['mr_map']
    if 'normal_map' in kw:
        def unit(a):return a/np.maximum(np.linalg.norm(a,axis=-1,keepdims=True),1.e-8)
        sample=kw['normal_map'].astype('f4')/127.5-1.
        gain=kw['normal_scale']
        sample[...,:2]*=gain
        n=_average(unit(sample))
        n[...,:2]/=gain
        result['normal_map']=byte(unit(n)*.5+.5)
    return result


def prepare(a,parts,bones,profile='high'):
    import finish,figure_rig
    library={m:finish.recipes(m) for m in sorted({q.material for q in parts})}
    import sys,tailor
    recipes,tables,report=tailor.plan(
        sys.modules[__name__],parts,library,'high' if profile=='mobile' else profile)
    for name,kwargs in sorted(recipes.items()):
        if profile=='mobile':kwargs=mobile_maps(name,kwargs)
        a.material(name,**kwargs)
    return [transfer(q,*tables[q.key],bones) if q.key in tables else q for q in parts]
