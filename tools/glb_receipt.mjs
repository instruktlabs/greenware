// Optional detail for glb_bridge.mjs. Inputs are trusted local files, validated
// and decoded by the bridge. No author program or linked sidecar is opened.
import {createHash} from 'node:crypto'
import {readFile} from 'node:fs/promises'
import {endianness} from 'node:os'
import {basename} from 'node:path'
import {parseArgs} from 'node:util'

const schema='greenware.glb-receipt/1'
const sha=v=>createHash('sha256').update(v).digest('hex')
const stable=v=>JSON.stringify(v,(_,x)=>x&&typeof x==='object'&&!Array.isArray(x)?
  Object.fromEntries(Object.keys(x).sort().map(k=>[k,x[k]])):x)
const digest=v=>sha(stable(v))
const json=bytes=>JSON.parse(bytes.toString('utf8').replace(/^\uFEFF/,''))
const valid=(ok,message)=>{if(!ok)throw Error(message)}
const labels=v=>Array.isArray(v)&&new Set(v).size===v.length&&
  v.every(x=>typeof x==='string'&&x.trim()&&x.length<=256)
const matrixI=[1,0,0,0,0,1,0,0,0,0,1,0,0,0,0,1]
const qI=[0,0,0,1],origin=[0,0,0],unit=[1,1,1]

function stream(a,hash){
  const v=a.getArray()
  return {type:a.getType(),component:a.getComponentType(),normalized:a.getNormalized(),
    count:a.getCount(),sha256:hash??sha(Buffer.from(v.buffer,v.byteOffset,v.byteLength))}
}

// Preserve the bridge's base-stream and winding rules. Hash each target across
// primitives by decoded data, independent of sparse or dense storage.
function meshes({doc,root,report}){
  const geometry=[],morphs=[],influences=[]
  const offsets=new Map()
  let i=0
  for(const [mesh,m] of root.listMeshes().entries()){
    const primitives=m.listPrimitives(),def=doc.meshes[mesh]
    const count=primitives[0].listTargets().length
    if(count){
      const names=def.extras?.targetNames??null
      const targets=Array.from({length:count},(_,j)=>{
        const channels=primitives.map(p=>{
          const t=p.listTargets()[j]
          return Object.fromEntries(t.listSemantics().sort().map(k=>[k,stream(t.getAttribute(k))]))
        })
        return {attributes:[...new Set(channels.flatMap(Object.keys))].sort(),sha256:digest(channels)}
      })
      morphs.push({mesh,names,named:labels(names)&&names.length===count&&
        new Set(names.map(v=>v.toLowerCase())).size===count,weights:def.weights??Array(count).fill(0),targets})
    }
    for(const [primitive,p] of primitives.entries()){
      const {attributes, ...base}=report.geometry[i++]
      const channels=Object.fromEntries(attributes.map(k=>{
        const n=offsets.get(k)??0
        offsets.set(k,n+1)
        return [k,stream(p.getAttribute(k),report.streams[k][n])]
      }))
      geometry.push({mesh,primitive,mode:p.getMode(),...base,attributes:channels})
      const sets=attributes.filter(k=>/^JOINTS_\d+$/.test(k))
      if(sets.length)influences.push({mesh,primitive,...weights(p,sets,base.vertices)})
    }
  }
  return {geometry,morphs,influences}
}

function weights(primitive,sets,n){
  // Include every numbered set and decode normalized unsigned weights.
  const pairs=sets.map(key=>{
    const a=primitive.getAttribute(key.replace('JOINTS','WEIGHTS'))
    return [primitive.getAttribute(key).getArray(),a.getArray(),({5121:255,5123:65535})[a.getComponentType()]??1]
  })
  let maxSumError=0,maxActive=0,highestJoint=-1
  for(let j=0;j<n;j++){
    let count=0,sum=0
    for(const [indices,values,scale] of pairs)for(let k=4*j;k<4*j+4;k++){
      if(values[k]!==0){count++;highestJoint=Math.max(highestJoint,indices[k])}
      sum+=values[k]/scale
    }
    maxSumError=Math.max(maxSumError,Math.abs(1-sum))
    maxActive=Math.max(maxActive,count)
  }
  return {sets:sets.length,maxActive,highestJoint,maxSumError}
}

function rest({doc,root}){
  const parents=new Map(),nodes=root.listNodes()
  for(const [i,n] of (doc.nodes??[]).entries())for(const j of n.children??[])parents.set(j,i)
  const local=(n)=>n.matrix?{matrix:n.matrix}:
    {translation:n.translation??origin,rotation:n.rotation??qI,scale:n.scale??unit}
  const scene={default:doc.scene??null,roots:(doc.scenes??[]).map(s=>s.nodes??[]),
    meshNames:(doc.meshes??[]).map(m=>m.name??null),
    nodes:(doc.nodes??[]).map((n,i)=>({
      name:n.name??null,parent:parents.get(i)??null,mesh:n.mesh??null,skin:n.skin??null,
      weights:n.weights??null,lod:n.extensions?.MSFT_lod?.ids??null,...local(n)
    }))}
  const skins=(doc.skins??[]).map((s,index)=>{
    const inv=root.listSkins()[index].getInverseBindMatrices()
    const indices=new Set(s.joints)
    let residual=0
    const joints=s.joints.map((node,k)=>{
      let parent=parents.get(node)
      while(parent!==undefined&&!indices.has(parent))parent=parents.get(parent)
      const world=nodes[node].getWorldMatrix()
      const bind=inv?inv.getElement(k,[]):matrixI
      for(let row=0;row<4;row++)for(let col=0;col<4;col++){
        let val=0
        for(let t=0;t<4;t++)val+=world[4*t+row]*bind[4*col+t]
        residual=Math.max(residual,Math.abs(val-Number(row===col)))
      }
      // Column-major world basis vectors include scale and any reflection.
      const v=[...world].map(x=>+x.toPrecision(10))
      return {node,name:scene.nodes[node].name,parent:parent??null,
        x:v.slice(0,3),y:v.slice(4,7),z:v.slice(8,11),origin:v.slice(12,15)}
    })
    return {name:s.name??null,skeleton:s.skeleton??null,joints,
      inverseBind:inv?stream(inv):null,maxWorldBindResidual:+residual.toPrecision(7)}
  })
  return {scene,skins}
}

function surfaces({doc,root}){
  // glTF Transform has one Texture object per image. The glTF sampler and
  // texture tables are separate, so swapping bindings remains observable.
  return {
    images:root.listTextures().map(t=>({mime:t.getMimeType(),sha256:sha(t.getImage())})),
    samplers:doc.samplers??[],textures:doc.textures??[],
    bindings:(doc.meshes??[]).map(m=>m.primitives.map(p=>p.material??null)),
    materials:(doc.materials??[]).map(m=>{
      const p=m.pbrMetallicRoughness??{}
      return {name:m.name??null,baseColor:p.baseColorFactor??[1,1,1,1],metallic:p.metallicFactor??1,
        roughness:p.roughnessFactor??1,emissive:m.emissiveFactor??origin,
        alpha:m.alphaMode??'OPAQUE',cutoff:m.alphaCutoff??.5,doubleSided:m.doubleSided??false,
        baseColorTexture:p.baseColorTexture??null,metallicRoughnessTexture:p.metallicRoughnessTexture??null,
        normalTexture:m.normalTexture??null,occlusionTexture:m.occlusionTexture??null,
        emissiveTexture:m.emissiveTexture??null,extensions:m.extensions??{},extrasSha256:m.extras?digest(m.extras):null}
    })
  }
}

function rigRecord(rig,model,external=false){
  valid(rig?.schema==='greenware.rig/1'&&rig.frame==='glTF_m_Yup_Zfront_xyzw'&&
    Number.isInteger(rig.skin)&&model.skins[rig.skin]&&Number.isInteger(rig.lod)&&rig.lod>=0&&
    /^[a-f0-9]{64}$/.test(rig.source_sha256)&&[rig.asset,rig.revision,rig.rest_pose].every(x=>labels([x])),
    'Expected greenware.rig/1 with identity, exact GLB hash, frame, skin, rest pose and LOD')
  if(external)valid(model.storage.sha256===rig.source_sha256,'Rig metadata is for another GLB revision')
  const joints=model.skins[rig.skin].joints,nodes=model.scene.nodes
  const names=joints.map(j=>j.name),roots=joints.filter(j=>j.parent===null)
  valid(labels(names)&&roots.length===1&&Array.isArray(rig.joints)&&rig.joints.length===joints.length,
    'Declared rig needs distinct joint names and one root')
  for(const [i,j] of joints.entries()){
    const n=nodes[j.node],b=rig.joints[i]
    valid(b.name===j.name&&b.parent===(j.parent===null?null:nodes[j.parent].name)&&
      !n.matrix&&stable(n.scale)===stable(unit)&&stable(b.translation)===stable(n.translation)&&
      stable(b.rotation)===stable(n.rotation),'Declared joint or rest pose mismatch at '+i)
    let up=n.parent
    while(up!==j.parent){
      const p=nodes[up]
      valid(j.parent===null&&p&&!p.matrix&&stable(p.translation)===stable(origin)&&
        stable(p.rotation)===stable(qI)&&stable(p.scale)===stable(unit),'Unexpected rig ancestor')
      up=p.parent
    }
  }
  const {roles,helpers={},controls=[]}=rig
  const values=[...Object.values(roles??{}),...Object.values(helpers)]
  valid(roles?.root===roots[0].name&&labels([...Object.keys(roles),...Object.keys(helpers)])&&
    labels(values)&&values.every(v=>names.includes(v))&&labels(controls),'Invalid joint roles, helpers or controls')
  return {schema:rig.schema,asset:rig.asset,revision:rig.revision,source_sha256:rig.source_sha256,
    frame:rig.frame,skin:rig.skin,rest_pose:rig.rest_pose,roles,helpers,controls,lod:rig.lod,
    provenanceSha256:digest(rig.provenance??{})}
}

function motions({doc,root},model){
  const nodes=root.listNodes()
  return root.listAnimations().map((a,i)=>{
    const info=doc.animations[i].extras?.greenware
    const channels=a.listChannels().map(ch=>{
      const s=ch.getSampler(),input=s.getInput(),output=s.getOutput()
      const node=nodes.indexOf(ch.getTargetNode()),path=ch.getTargetPath(),interp=s.getInterpolation()
      const item={node,path,interp,input:stream(input),output:stream(output)}
      if(path==='weights'){
        const m=model.morphs.find(m=>m.mesh===model.scene.nodes[node].mesh)
        const data=output.getArray(),size=m.targets.length,cubic=interp==='CUBICSPLINE'
        if(info?.schema==='greenware.motion/1'){
          valid(m.named&&interp==='LINEAR'&&m.names.every((name,j)=>{
            const track=info.controls?.[name]
            return Array.isArray(track)&&track.length===input.getCount()&&
              track.every((value,t)=>Number.isFinite(value)&&Math.fround(value)===data[t*size+j])
          }),'Annotated controls and morph weight columns disagree')
        }
        item.keyRanges=Array.from({length:size},(_,slot)=>{
          // CUBICSPLINE packs in-tangent, value and out-tangent at each key.
          let low=Infinity,high=-Infinity
          for(let t=slot+(cubic?size:0);t<data.length;t+=cubic?3*size:size){
            low=Math.min(low,data[t]);high=Math.max(high,data[t])
          }
          return [low,high]
        })
      }
      return item
    })
    const result={name:a.getName(),channels}
    if(info!==undefined){
      valid(info?.schema==='greenware.motion/1'&&a.getName()===info.name,'Unknown Greenware motion or changed name')
      const rig=rigRecord(info.rig,model)
      const controls=Object.keys(info.controls??{}).sort(),contacts=Object.keys(info.contacts??{}).sort()
      const n=info.center?.length
      valid(Number.isInteger(info.hz)&&info.hz>=1&&info.hz<=1000&&n>=2&&info.velocity?.length===n&&
        controls.every(k=>rig.controls.includes(k)&&info.controls[k].length===n)&&
        contacts.every(k=>info.contacts[k].length===n)&&(!info.phase||info.phase.length===n),
        'Invalid Greenware clip dimensions or undeclared control')
      for(const s of a.listSamplers()){
        const t=s.getInput().getArray()
        valid(t.length===n&&t.every((v,j)=>v===Math.fround(j/info.hz)),'Changed annotated clip clock')
      }
      result.performance={schema:info.schema,hz:info.hz,samples:n,contacts,controls,
        events:info.events?.length??0,phaseTicks:info.phase?.filter(t=>t!==null).length??0,
        retargetFields:Object.keys(info.retarget??{}).sort(),sha256:digest(info),rig}
    }
    return result
  })
}

async function identity({doc,source},model,metadata){
  const ref=doc.asset.extras?.greenware
  const data={generator:doc.asset.generator??null,version:doc.asset.version,
    copyrightSha256:doc.asset.copyright?sha(doc.asset.copyright):null,
    sidecar:ref?.sidecar??null,sidecarSha256:ref?.sha256??null}
  if(!metadata)return data
  const bytes=await readFile(metadata),extra=json(bytes)
  if(extra.schema==='greenware.rig/1'){
    data.rig=rigRecord(extra,model,true)
  }else{
    valid(ref?.sidecar===basename(metadata)&&ref?.sha256===sha(bytes)&&Array.isArray(extra.levels),
      'Expected the exact linked Greenware sidecar or a greenware.rig/1 declaration')
    const levels=extra.levels.flatMap((row,i)=>row.file===basename(source)?[i]:[])
    valid(levels.length===1,'No unique matching filename among the declared levels')
    data.bundle={asset:extra.asset,greenware:extra.greenware,fingerprint:extra.fingerprint,
      lod:levels[0],levels:extra.levels.length,provenanceSha256:digest([extra.source,extra.authors,extra.licence])}
  }
  return data
}

async function receipt(input,metadata){
  valid(endianness()==='LE','Requires a little-endian host')
  const {doc,report}=input
  const storage={sha256:report.sha256,bytes:report.bytes,used:[...report.extensions].sort(),
    required:[...(doc.extensionsRequired??[])].sort(),sparseAccessors:(doc.accessors??[]).filter(a=>a.sparse).length}
  const model={schema,storage,validation:{errors:report.errors,warnings:report.warnings},
    frame:{units:'metres',up:'+Y',front:'+Z',handedness:'right',quaternion:'xyzw'},
    ...rest(input),...meshes(input),pbr:surfaces(input)}
  if(report.warnings)model.validation.warningCodes=[...new Set(
    input.issues.messages.filter(m=>m.severity===1).map(m=>m.code))].sort()
  model.identity=await identity(input,model,metadata)
  model.animations=motions(input,model)
  return model
}

// Exporters often reorder a skin. Compare world frames independently of the
// required byte and slot checks, using shared declarations when available.
function jointDrift(before,after){
  function rig(model,skin){
    return [model.identity.rig,...model.animations.map(a=>a.performance?.rig)].find(r=>r?.skin===skin)
  }
  function entries(joints,r){
    const labels=new Map()
    if(r)for(const field of ['roles','helpers'])for(const [key,name] of Object.entries(r[field]))
      labels.set(name,field+'/'+key)
    const table=new Map()
    for(const [i,j] of joints.entries()){
      if(!j.name)continue
      const key=labels.get(j.name)??'name/'+j.name
      table.set(key,table.has(key)?null:{i,j})
    }
    return table
  }
  const rows=[]
  for(let i=0;i<Math.min(before.skins.length,after.skins.length);i++){
    const a=before.skins[i].joints,b=after.skins[i].joints,ra=rig(before,i),rb=rig(after,i)
    const left=entries(a,rb&&ra),right=entries(b,ra&&rb),origins=[]
    const r={skin:i,byDeclaration:0,byName:0,reordered:0,renamed:0,unmatchedBefore:a.length,
      unmatchedAfter:b.length,zeroAxes:0,maxOriginMm:0,maxAxisDegrees:0,maxScaleChange:0}
    for(const [key,source] of left){
      const target=right.get(key)
      if(!source||!target)continue
      const first=source.j,last=target.j
      r[key.startsWith('name/')?'byName':'byDeclaration']++
      r.unmatchedBefore--;r.unmatchedAfter--
      if(source.i!==target.i)r.reordered++
      if(first.name!==last.name)r.renamed++
      const xyzMm=last.origin.map((v,k)=>1000*(v-first.origin[k]))
      const mm=Math.hypot(...xyzMm)
      if(mm>0)origins.push({joint:key,mm,xyzMm})
      if(mm>r.maxOriginMm){r.maxOriginMm=mm;r.originJoint=key}
      for(const axis of ['x','y','z']){
        const [x,y,z]=first[axis],[u,v,w]=last[axis]
        const s=Math.hypot(x,y,z),t=Math.hypot(u,v,w)
        r.maxScaleChange=Math.max(r.maxScaleChange,Math.abs(s-t))
        if(!s||!t){r.zeroAxes++;continue}
        const angle=Math.atan2(Math.hypot(y*w-z*v,z*u-x*w,x*v-y*u),x*u+y*v+z*w)*180/Math.PI
        if(angle>r.maxAxisDegrees){r.maxAxisDegrees=angle;r.axisJoint=key;r.axis=axis}
      }
    }
    if(origins.length)r.largestOriginChanges=origins.sort((a,b)=>b.mm-a.mm).slice(0,8)
    rows.push(r)
  }
  return rows
}

// Compare the decoded sections separately from byte identity. Show bounded
// JSON pointer examples so a large mesh cannot swamp a changed joint or grip.
function compare(before,after){
  const sections=Object.keys(after).filter(k=>k!=='schema')
  valid(before?.schema===schema&&sections.every(k=>Object.hasOwn(before,k))&&
    Object.keys(before).length===sections.length+1,'Expected a complete '+schema+' baseline')
  const differences={}
  for(const section of sections){
    let count=0
    const examples=[]
    function visit(a,b,path){
      if(a===b)return
      if(a&&b&&typeof a==='object'&&typeof b==='object'&&Array.isArray(a)===Array.isArray(b)){
        const keys=[...new Set([...Object.keys(a),...Object.keys(b)])].sort()
        for(const k of keys)visit(Object.hasOwn(a,k)?a[k]:undefined,Object.hasOwn(b,k)?b[k]:undefined,
          path+'/'+k.replaceAll('~','~0').replaceAll('/','~1'))
        return
      }
      count++
      if(examples.length<8){
        const short=x=>x&&typeof x==='object'?{sha256:digest(x)}:x
        examples.push({path,before:short(a),after:short(b)})
      }
    }
    visit(before[section],after[section],'/'+section)
    if(count)differences[section]={count,examples}
  }
  const changed=Object.keys(differences)
  return {schema:'greenware.glb-comparison/1',before:before.storage.sha256,after:after.storage.sha256,
    sameBytes:before.storage.sha256===after.storage.sha256,
    sameDecodedSections:changed.every(k=>k==='storage'),changed,
    jointDrift:jointDrift(before,after),differences}
}

export async function inspect(input,args){
  const {values:v}=parseArgs({args,options:{receipt:{type:'boolean'},compare:{type:'string'},
    metadata:{type:'string'},strict:{type:'boolean'}}})
  valid((!!v.receipt!==!!v.compare)&&(!v.strict||v.compare),'Choose --receipt or --compare BASELINE.json [--strict]')
  const after=await receipt(input,v.metadata)
  const out=v.compare?compare(json(await readFile(v.compare)),after):after
  console.log(JSON.stringify(out,null,2))
  if(v.strict&&out.changed.length)process.exitCode=2
}
