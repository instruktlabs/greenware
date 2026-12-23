import assert from 'node:assert/strict'
import { createHash } from 'node:crypto'
import { readFileSync } from 'node:fs'

const digest = bytes => createHash('sha256').update(bytes).digest('hex')
const lock = JSON.parse(readFileSync(new URL('./workshops.lock.json', import.meta.url), 'utf8'))

export function workshopMode(env = process.env) {
  const value = env.GREENWARE_SITE_WORKSHOPS ?? '0'
  assert(['0','1'].includes(value), 'Set GREENWARE_SITE_WORKSHOPS to 0 or 1')
  if (value === '1') assert(env.GREENWARE_LOCAL_STUDIES !== '1', 'Select only one collection')
  return value === '1'
}

// Read only reviewed bytes. Neither a staging directory scan nor a manifest supplied
// with the media may add files to the delivery. Check the same lock after Vite emits.
export function checkedWorkshops(read) {
  const manifest = read('library/workshops.json')
  assert.equal(digest(manifest), lock.digest, 'Workshop inventory or credit changed')
  const {entries, files, media} = JSON.parse(manifest)
  assert.equal(entries.length, lock.entries)
  assert.deepEqual(Object.keys(files).sort(), Object.keys(lock.files).sort())
  assert.deepEqual(Object.keys(media).sort(), Object.keys(lock.models).sort())
  assert.deepEqual(entries.map(row=>row.id).concat('runoff').sort(), Object.keys(media).sort())
  for (const row of entries) {
    assert(row.edit && files[row.entry] && lock.groups.includes(row.entry.split('/')[0]))
  }
  for (const [name,source] of Object.entries(files)) {
    assert.equal(digest(source), lock.files[name], name)
    const id = [...source.matchAll(/^# greenware-remix ([0-9a-f]{64})$/gm)].at(-1)?.[1]
    if (id) {
      const record = name.slice(0, name.lastIndexOf('/')+1)+'remix-'+id+'.json'
      assert.equal(lock.files[record], id, 'Missing remix credit for '+name)
    }
  }
  const urls = new Set()
  function checked(url) {
    assert(/^\/library\/[0-9a-f]{20}\.(bin|glb|jpg)$/.test(url))
    const bytes = read(url.slice(1))
    assert.equal(digest(bytes), lock.media[url], url)
    assert(bytes.length > 0 && bytes.length < 25*1024*1024)
    urls.add(url)
    return bytes
  }
  for (const [id,item] of Object.entries(media)) {
    const hash = createHash('sha256')
    for (const chunk of item.model) hash.update(checked(chunk))
    assert.equal(hash.digest('hex'), lock.models[id], 'Model assembly changed for '+id)
    checked(item.poster)
  }
  assert.deepEqual([...urls].sort(), Object.keys(lock.media).sort())
  return {manifest, media, files:[...urls].map(url=>url.slice(1))}
}

// The reviewed set also holds four workshops that never joined the example library. Their files stay in
// staging. A build delivers only what a visitor can search, copy and read: Dove Wash.
export function offered({manifest, media}, workshops = ['dove']) {
  const {entries, files, ...rest} = JSON.parse(manifest)
  const kept = path => workshops.includes(path.split('/')[0])
  const rows = entries.filter(row => kept(row.entry))
  const models = Object.fromEntries(Object.entries(media).filter(([id]) => id === 'runoff' || rows.some(r => r.id === id)))
  const pack = {...rest, entries: rows, files: Object.fromEntries(Object.entries(files).filter(([name]) => kept(name))), media: models}
  return {manifest: Buffer.from(JSON.stringify(pack)), media: models,
    files: [...new Set(Object.values(models).flatMap(item => [...item.model, item.poster]))].map(url => url.slice(1))}
}
