// Local glTF Transform reader for self-contained, trusted static designs.
// node tools/glb_bridge.mjs TOOL_ROOT INPUT.glb NEW_FOLDER asset_name
// node tools/glb_bridge.mjs TOOL_ROOT INPUT.glb --inspect
// node tools/glb_bridge.mjs TOOL_ROOT INPUT.glb --receipt [--metadata declaration.json]
// node tools/glb_bridge.mjs TOOL_ROOT INPUT.glb --compare baseline.json [--metadata declaration.json] [--strict]
import {createHash} from 'node:crypto'
import {readFile,writeFile,mkdir,copyFile} from 'node:fs/promises'
import {createRequire} from 'node:module'
import {resolve,join} from 'node:path'
import {endianness} from 'node:os'

const [tools,source,out,name] = process.argv.slice(2)
const receipt=out==='--receipt'||out==='--compare'
if(!tools || !source || !out || (!receipt && out!=='--inspect' && !/^[a-z][a-z0-9_]{0,39}$/.test(name||'')))
  throw Error('Supply a trusted package root, input GLB, fresh output directory and lowercase asset name, or --inspect.')
const load=createRequire(resolve(tools,'package.json'))
const {NodeIO}=load('@gltf-transform/core')
const {ALL_EXTENSIONS}=load('@gltf-transform/extensions')
const {MeshoptDecoder}=load('meshoptimizer')
const validator=load('gltf-validator')
const raw=await readFile(source)
if(raw.toString('ascii',0,4)!=='glTF'||raw.readUInt32LE(4)!==2||raw.readUInt32LE(8)!==raw.length)
  throw Error('Expected a complete glTF 2.0 binary.')
const doc=JSON.parse(raw.toString('utf8',20,20+raw.readUInt32LE(12)))
for(const item of [...(doc.buffers||[]),...(doc.images||[])])
  if('uri' in item)throw Error('Use a self-contained GLB with embedded resources.')
const audit=await validator.validateBytes(new Uint8Array(raw),{maxIssues:100})
if(audit.issues.numErrors)throw Error('Validation failed '+JSON.stringify(audit.issues.messages.slice(0,3)))
await MeshoptDecoder.ready
const io=new NodeIO().registerExtensions(ALL_EXTENSIONS).registerDependencies({'meshopt.decoder':MeshoptDecoder})
const root=(await io.readBinary(raw)).getRoot()
const sha=data=>createHash('sha256').update(data).digest('hex')
const report={sha256:sha(raw),bytes:raw.byteLength,errors:audit.issues.numErrors,warnings:audit.issues.numWarnings,
  generator:doc.asset.generator,extensions:doc.extensionsUsed||[],skins:root.listSkins().length,
  clips:root.listAnimations().map(a=>a.getName()),materials:root.listMaterials().map(m=>m.getName()),
  geometry:[],streams:{}}
for(const mesh of root.listMeshes())for(const prim of mesh.listPrimitives()){
  const entry={vertices:prim.getAttribute('POSITION').getCount(),indices:prim.getIndices()?.getCount()||0,
    attributes:prim.listSemantics().sort()}
  const indices=prim.getIndices()?.getArray()
  if(indices){
    const canonical=Uint32Array.from(indices)
    // The meshopt triangle codec can rotate a triangle's first corner while
    // preserving winding. Compare the ordered faces independently of this.
    if(prim.getMode()===4)for(let i=0;i<canonical.length;i+=3){
      const a=canonical[i],b=canonical[i+1],c=canonical[i+2]
      if(b<a && b<=c)canonical.set([b,c,a],i)
      else if(c<a && c<b)canonical.set([c,a,b],i)
    }
    entry.orderedTopology=sha(Buffer.from(canonical.buffer))
  }
  for(const key of entry.attributes){
    const values=prim.getAttribute(key).getArray()
    report.streams[key]??=[]
    report.streams[key].push(sha(Buffer.from(values.buffer,values.byteOffset,values.byteLength)))
  }
  report.geometry.push(entry)
}
if(receipt){
  const {inspect}=await import('./glb_receipt.mjs')
  await inspect({source,doc,root,report,issues:audit.issues},process.argv.slice(4))
}else if(out==='--inspect'){
  console.log(JSON.stringify(report))
  process.exitCode=0
}else await convert()

async function convert(){
  if(endianness()!=='LE')throw Error('Requires a little-endian host.')
  if(report.skins||report.clips.length||root.listScenes().length!==1)throw Error('Freeze one static scene first.')
  if(report.extensions.some(e=>!['EXT_meshopt_compression','KHR_mesh_quantization'].includes(e)))
    throw Error('Unsupported extension. Bake extensions into plain static primitives first.')
  const parts=[],materials={},blocks=[],images=new Map()
  let length=0
  function store(bytes){
    if(length+bytes.byteLength>64*1024*1024)throw Error('Split large designs into smaller assets.')
    const start=length
    blocks.push(bytes)
    length+=bytes.byteLength
    if(length%4){blocks.push(Buffer.alloc(4-length%4));length+=4-length%4}
    return start
  }
  function material(m){
    const key=m?'surface'+root.listMaterials().indexOf(m):'default'
    if(key in materials)return key
    const settings=materials[key]={}
    if(!m){settings.base_color=[1,1,1,1];settings.metallic=1;settings.roughness=1;return key}
    settings.base_color=m.getBaseColorFactor()
    settings.metallic=m.getMetallicFactor()
    settings.roughness=m.getRoughnessFactor()
    settings.double_sided=m.getDoubleSided()
    settings.alpha_mode=m.getAlphaMode()
    if(settings.alpha_mode==='MASK')settings.alpha_cutoff=m.getAlphaCutoff()
    if(m.getEmissiveTexture())throw Error('Bake or remove emissive maps before import.')
    if(m.getEmissiveFactor().some(c=>c>0))settings.glow=m.getEmissiveFactor()
    for(const [slot,method] of [['base_map','BaseColor'],['mr_map','MetallicRoughness'],
                              ['normal_map','Normal'],['occlusion_map','Occlusion']]){
      const map=m['get'+method+'Texture']()
      if(!map)continue
      const info=m['get'+method+'TextureInfo']()
      if(map.getMimeType()!=='image/png'||info.getTexCoord()!==0||info.getWrapS()!==10497||info.getWrapT()!==10497)
        throw Error('Provide embedded PNG maps with repeat wrapping on UV0.')
      const bytes=map.getImage()
      if(!images.has(map))images.set(map,[store(bytes),bytes.byteLength])
      settings[slot]={image:images.get(map)}
      if(slot==='normal_map')settings.normal_scale=m.getNormalScale()
      if(slot==='occlusion_map')settings.occlusion_strength=m.getOcclusionStrength()
    }
    return key
  }
  root.listScenes()[0].traverse(node=>{
    const mesh=node.getMesh()
    if(!mesh)return
    for(const prim of mesh.listPrimitives()){
      if(prim.listTargets().length||prim.getMode()!==4)throw Error('Use static triangles without shape targets.')
      const streams={}
      const keys=prim.listSemantics()
      if(keys.some(k=>!['POSITION','NORMAL','TEXCOORD_0','COLOR_0'].includes(k)))
        throw Error('Use only position, normal, UV0 and color. Additional streams cannot be preserved.')
      for(const key of keys){
        const a=prim.getAttribute(key),n=a.getCount(),size=a.getElementSize()
        if(n>500000)throw Error('Too many vertices in one primitive.')
        const values=new Float32Array(n*size),tmp=[]
        for(let i=0;i<n;i++)values.set(a.getElement(i,tmp),i*size)
        streams[key]=[store(Buffer.from(values.buffer)),n,size,'<f4']
      }
      const source=prim.getIndices()?.getArray()
      const ix=source?Uint32Array.from(source):Uint32Array.from({length:streams.POSITION[1]},(_,i)=>i)
      streams.indices=[store(Buffer.from(ix.buffer)),ix.length/3,3,'<u4']
      parts.push({node:node.getName(),group:'part'+parts.length,world:node.getWorldMatrix(),
                  material:material(prim.getMaterial()),streams})
    }
  })
  if(!parts.length)throw Error('No triangle primitives.')
  const data={asset:name,source:report,materials,parts}
  await mkdir(out)
  await writeFile(join(out,'arrays.bin'),Buffer.concat(blocks),{flag:'wx'})
  await writeFile(join(out,'parts.json'),JSON.stringify(data,null,2)+'\n',{flag:'wx'})
  await copyFile(new URL('./static_mesh.gw.py.in',import.meta.url),join(out,name+'.gw.py'))
  console.log(JSON.stringify({asset:name,parts:parts.length,bytes:length,validatorWarnings:report.warnings}))
}
