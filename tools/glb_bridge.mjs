// Turn a static GLB you trust into a Greenware program, or print what a GLB holds.
//   node tools/glb_bridge.mjs TOOLS INPUT.glb NEW_FOLDER asset_name
//   node tools/glb_bridge.mjs TOOLS INPUT.glb --inspect
// TOOLS is the folder whose node_modules holds the packages listed in docs/external-modeling.md.
import {createHash} from 'node:crypto'
import {existsSync} from 'node:fs'
import {copyFile, mkdir, readFile, writeFile} from 'node:fs/promises'
import {createRequire} from 'node:module'
import {join, resolve} from 'node:path'

const [tools, source, out, name] = process.argv.slice(2)
if (!tools || !source || !out || out !== '--inspect' && !/^[a-z][a-z0-9_]{0,39}$/.test(name || ''))
  stop('give the tools folder, the GLB, a new folder and a name of lowercase letters, digits and _, or --inspect')
if (existsSync(out)) stop(`${out} exists: give a new folder, so no program is replaced`)
const load = createRequire(resolve(tools, 'package.json'))
const {NodeIO} = load('@gltf-transform/core')
const {ALL_EXTENSIONS} = load('@gltf-transform/extensions')
const {MeshoptDecoder} = load('meshoptimizer')
const validator = load('gltf-validator')

const raw = await readFile(source)
if (raw.length < 20 || raw.toString('latin1', 0, 4) !== 'glTF' || raw.readUInt32LE(8) !== raw.length)
  stop('the input is not a whole binary glTF file')
const doc = JSON.parse(raw.toString('utf8', 20, 20 + raw.readUInt32LE(12)))
if ([...doc.buffers || [], ...doc.images || []].some(item => 'uri' in item))
  stop('the GLB points at other files: export it with its data and images inside')
const {issues} = await validator.validateBytes(new Uint8Array(raw), {maxIssues: 100})
if (issues.numErrors) stop('the GLB is not valid glTF: ' + issues.messages.find(m => m.severity === 0).message)
await MeshoptDecoder.ready
const io = new NodeIO().registerExtensions(ALL_EXTENSIONS).registerDependencies({'meshopt.decoder': MeshoptDecoder})
const root = (await io.readBinary(raw)).getRoot()
const report = inspect()
if (out === '--inspect') console.log(JSON.stringify(report, null, 2))
else await convert()

function stop(why) {
  console.error(why)
  process.exit(1)
}

function sha(array) {
  return createHash('sha256').update(new Uint8Array(array.buffer, array.byteOffset, array.byteLength)).digest('hex')
}

// Hashes of the decoded numbers, so two files can be compared whatever their compression.
function inspect() {
  const geometry = []
  for (const mesh of root.listMeshes()) for (const prim of mesh.listPrimitives()) {
    const indices = prim.getIndices(), streams = {}
    for (const key of prim.listSemantics().sort()) streams[key] = sha(prim.getAttribute(key).getArray())
    if (indices) streams.indices = sha(firstCorners(indices.getArray(), prim.getMode()))
    geometry.push({vertices: prim.getAttribute('POSITION').getCount(), indices: indices?.getCount() || 0, streams})
  }
  return {sha256: sha(raw), bytes: raw.length, warnings: issues.numWarnings, extensions: doc.extensionsUsed || [],
    skins: root.listSkins().length, clips: root.listAnimations().map(clip => clip.getName()),
    materials: root.listMaterials().map(material => material.getName()), geometry}
}

// Compression may start a triangle at another corner and keep its winding. Start each at its lowest index.
function firstCorners(array, mode) {
  const out = Uint32Array.from(array)
  if (mode === 4) for (let i = 0; i < out.length; i += 3) {
    const [a, b, c] = out.subarray(i, i + 3)
    if (b < a && b <= c) out.set([b, c, a], i)
    else if (c < a && c < b) out.set([c, a, b], i)
  }
  return out
}

async function convert() {
  if (report.skins || report.clips.length || root.listScenes().length !== 1)
    stop('the GLB has a skin, a clip or more than one scene: export one still scene')
  const other = report.extensions.filter(e => !['EXT_meshopt_compression', 'KHR_mesh_quantization'].includes(e))
  if (other.length) stop(`the GLB uses ${other.join(', ')}: export it with plain materials and geometry`)
  const blocks = [], materials = {}, parts = [], images = new Map()
  let length = 0

  function store(array) {
    const start = length, bytes = Buffer.from(array.buffer, array.byteOffset, array.byteLength)
    blocks.push(bytes, Buffer.alloc(-bytes.length & 3))
    length += bytes.length + (-bytes.length & 3)
    if (length > 64 * 1024 * 1024) stop('the GLB decodes to more than 64 MiB: split it into smaller assets')
    return start
  }

  function material(m) {
    const key = m ? 'surface' + root.listMaterials().indexOf(m) : 'default'
    if (key in materials) return key
    if (!m) {  // what glTF gives a primitive without a material
      materials[key] = {base_color: [1, 1, 1, 1], metallic: 1, roughness: 1}
      return key
    }
    if (m.getEmissiveTexture()) stop(`material ${m.getName()} has an emissive map: remove it or bake it into the color`)
    const made = materials[key] = {base_color: m.getBaseColorFactor(), metallic: m.getMetallicFactor(),
      roughness: m.getRoughnessFactor(), double_sided: m.getDoubleSided(), alpha_mode: m.getAlphaMode()}
    if (made.alpha_mode === 'MASK') made.alpha_cutoff = m.getAlphaCutoff()
    if (m.getEmissiveFactor().some(c => c > 0)) made.glow = m.getEmissiveFactor()
    for (const [slot, method] of [['base_map', 'BaseColor'], ['mr_map', 'MetallicRoughness'],
      ['normal_map', 'Normal'], ['occlusion_map', 'Occlusion']]) {
      const map = m[`get${method}Texture`]()
      if (!map) continue
      const info = m[`get${method}TextureInfo`]()
      if (map.getMimeType() !== 'image/png' || info.getTexCoord() !== 0 || info.getWrapS() !== 10497
        || info.getWrapT() !== 10497)
        stop(`the ${method} map of ${m.getName()} must be a PNG on the first UV set with repeat wrapping`)
      if (!images.has(map)) images.set(map, [store(map.getImage()), map.getImage().byteLength])
      made[slot] = {image: images.get(map)}
      if (slot === 'normal_map') made.normal_scale = m.getNormalScale()
      if (slot === 'occlusion_map') made.occlusion_strength = m.getOcclusionStrength()
    }
    return key
  }

  root.listScenes()[0].traverse(node => {
    for (const prim of node.getMesh()?.listPrimitives() || []) {
      if (prim.listTargets().length || prim.getMode() !== 4)
        stop(`${node.getName()} is not plain triangles: apply shape keys and convert strips or lines`)
      const streams = {}
      for (const key of prim.listSemantics()) {
        if (!['POSITION', 'NORMAL', 'TEXCOORD_0', 'COLOR_0'].includes(key))
          stop(`${node.getName()} carries ${key}: only positions, normals, one UV set and one color can be kept`)
        const from = prim.getAttribute(key), count = from.getCount(), size = from.getElementSize()
        const values = new Float32Array(count * size), row = []
        for (let i = 0; i < count; i++) values.set(from.getElement(i, row), i * size)
        streams[key] = [store(values), count, size, '<f4']
      }
      const indices = prim.getIndices()
      const corners = indices ? Uint32Array.from(indices.getArray())
        : Uint32Array.from({length: streams.POSITION[1]}, (_, i) => i)
      streams.indices = [store(corners), corners.length / 3, 3, '<u4']
      parts.push({node: node.getName(), group: 'part' + parts.length, world: node.getWorldMatrix(),
        material: material(prim.getMaterial()), streams})
    }
  })
  if (!parts.length) stop('the GLB has no triangles')
  await mkdir(out, {recursive: true})
  await writeFile(join(out, 'arrays.bin'), Buffer.concat(blocks))
  const from = {sha256: report.sha256, bytes: report.bytes}
  await writeFile(join(out, 'parts.json'), JSON.stringify({asset: name, source: from, materials, parts}, null, 2) + '\n')
  await copyFile(new URL('./static_mesh.gw.py.in', import.meta.url), join(out, name + '.gw.py'))
  console.log(JSON.stringify({asset: name, parts: parts.length, bytes: length}))
}
