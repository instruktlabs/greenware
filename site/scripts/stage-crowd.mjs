// Stage the background crowd. Run from site/, after the commands in examples/bystanders/README.md:
//   node scripts/stage-crowd.mjs ../out/crowd/people.glb ../out/crowd/crowd.json
// The picture sheets are in the repository, so the build takes them from tools/crowd/pictures.
import assert from 'node:assert/strict'
import { createHash } from 'node:crypto'
import { mkdirSync, readFileSync, writeFileSync } from 'node:fs'
import { readCrowd } from '../../tools/crowd/choose.js'

const [model, placed] = process.argv.slice(2)
assert(model && placed, 'Provide the packed people and crowd.json')
const people = readFileSync(model), places = readFileSync(placed)
const names = new Set(readCrowd(people.buffer.slice(people.byteOffset, people.byteOffset + people.length)).people.map(p => p.name))
const crowd = JSON.parse(places)
assert.equal(crowd.schema, 1)
for (const kind of ['faces', 'garments'])
  assert(crowd.pictures?.[kind]?.endsWith(`tools/crowd/pictures/${kind}.json`), `Place the crowd with the ${kind} sheet in tools/crowd/pictures`)
assert(crowd.people.every(p => names.has(p.look)), 'Somebody in crowd.json has a look that the packed people lack')

function stage(data, ending) {
  assert(data.length && data.length < 25 * 1024 * 1024, 'A static file must fit the deployment limit')
  const sha256 = createHash('sha256').update(data).digest('hex'), file = `crowd-${sha256.slice(0, 12)}.${ending}`
  writeFileSync('public/models/' + file, data)
  return { file, bytes: data.length, sha256 }
}
mkdirSync('public/models', { recursive: true })
const record = { people: stage(people, 'glb'), places: stage(places, 'json') }
writeFileSync('src/data/crowd.json', JSON.stringify(record, null, 2) + '\n')
console.log('Staged', crowd.people.length, 'people:', record.people.file, 'and', record.places.file)
