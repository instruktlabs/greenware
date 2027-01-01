// Independently inspect the final bytes, including all static routes, metadata and Cloudflare staging.
import assert from 'node:assert/strict'
import { execFileSync } from 'node:child_process'
import { createHash } from 'node:crypto'
import { existsSync, readdirSync, readFileSync, lstatSync } from 'node:fs'
import { gunzipSync } from 'node:zlib'
import { ORIGIN, variant, released, unreleased } from './variant.mjs'
import { loadWalkthroughs, sitePages, WALKTHROUGH_SPECS } from './site-pages.mjs'
import { readExampleIndex, shownExamples } from './excerpts.mjs'

import { checkedWorkshops, offered, workshopMode } from './workshops.mjs'
import { displaySources } from './sources.mjs'
const workshops = workshopMode()
const { indexable, figure } = variant()
const digest = buf => createHash('sha256').update(buf).digest('hex')
// Another folder can be checked while build/ is on show.
const build = process.env.GREENWARE_SITE_BUILD ?? 'build'
const read = file => readFileSync(build + '/' + file)
const readText = file => read(file).toString('utf8')
const record = file => JSON.parse(readFileSync(file, 'utf8'))
const flags = new Set(process.argv.slice(2))
for (const flag of flags) assert(['--cloudflare', '--require-film'].includes(flag), 'Unknown option ' + flag)

function inventory(root) {
  const files = []
  function visit(path) {
    const entry = lstatSync(root + path)
    if (entry.isDirectory()) {
      for (const name of readdirSync(root + path)) visit(path + '/' + name)
      return
    }
    assert(entry.isFile() && entry.size > 0 && entry.size < 25 * 1024 * 1024, 'Unexpected entry ' + path)
    files.push(path.slice(1))
  }
  visit('')
  return files.sort()
}

const files = inventory(build)

// Fingerprinted resources can live in a cache for a year. Covers and routes revalidate.
const rules = readText('_headers').replaceAll('\r', '').trim().split(/\n(?=\/)/)
const paths = new Map(rules.map(block => {
  const [route, ...headers] = block.split('\n')
  return [route, headers.map(line => line.trim())]
}))
assert.equal(paths.size, rules.length, 'Duplicate header block')
for (const route of ['/models/*', '/assets/*', '/film/*'])
  assert.deepEqual(paths.get(route), ['Cache-Control: public, max-age=31536000, immutable'], route)
assert.deepEqual(paths.get('/stills/*'), ['Cache-Control: public, max-age=0, must-revalidate'])
const expectedGlobalHeaders = [
  'Referrer-Policy: strict-origin-when-cross-origin',
  'X-Content-Type-Options: nosniff',
  'Permissions-Policy: microphone=(), camera=(), geolocation=()',
  ...(indexable ? [] : ['X-Robots-Tag: noindex, nofollow']),
]
assert.deepEqual(paths.get('/*'), expectedGlobalHeaders)
assert.equal(paths.size, 5)

const slugs = WALKTHROUGH_SPECS.map(w => w.slug)
const expected = [
  'index.html',
  '404.html',
  '_headers',
  'robots.txt',
  'sitemap.xml',
  'llms.txt',
  'examples-index.v1.json',
  'docs/index.html', 'docs.md',
  'code/index.html',
  'code.md',
  ...slugs.flatMap(slug => [`code/${slug}/index.html`, `code/${slug}.md`]),
  'identity/notices.txt',
  'identity/sprout.svg',
  'identity/sprout.webp',
]
// Only the versioned catalogue may enter the release. Never accept local studies.
assert(!files.includes('library/studies.json'))
assert.equal(files.includes('dove/index.html'),workshops)
expected.push('examples/index.html','gallery/index.html','saltline/index.html','crowd/index.html','library/index.json','library/sources.json')
const library = JSON.parse(readText('library/index.json'))
const catalog = shownExamples(record('../examples/index.json'), figure)
const sources = JSON.parse(readText('library/sources.json'))
const originals = displaySources('../examples', figure)
const listed = Object.entries(catalog.workshops).flatMap(([folder, names]) => names.filter(n => n.endsWith('.py')).map(n => folder + '/' + n))
// These two hold mesh data. The page links to them.
assert.deepEqual(listed.filter(path => !(path in originals)), [...(figure && listed.includes('bane/reduction_data.py') && !('bane/reduction_data.py' in originals) ? ['bane/reduction_data.py'] : []), 'saltline/afterglow_clothing.py', 'saltline/redline_clothing.py'])
// The reviewed workshops supply the Dove Wash models.
assert.deepEqual(Object.keys(library).sort(),catalog.examples.filter(e=>!e.entry.startsWith('dove/')).map(e=>e.id).sort())
const workshop = 'pumpvault/workshop.py'
assert.deepEqual({...sources,[workshop]:sources[workshop].replace(/(parent\.matrix|\b[prn]) @ (?=self\.matrix|self\.origin|np\.stack)/g,'$1@')},originals)
const previews = new Set()
for (const item of Object.values(library)) {
  for (const path of [item.model,item.poster]) {
    if (path.startsWith('/models/')) {
      assert(files.includes(path.slice(1)))
      continue
    }
    assert(/^\/library\/[0-9a-f]{20}\.(jpg|glb)$/.test(path))
    const file = path.slice(1)
    assert.equal(file.split('/')[1].split('.')[0],digest(read(file)).slice(0,20))
    previews.add(file)
  }
}
if (workshops) {
  // The staged set is locked. The build carries its Dove Wash part, and nothing of the workshops only the site had.
  const pack = offered(checkedWorkshops(path => readFileSync('public/' + path)))
  assert(read('library/workshops.json').equals(pack.manifest), 'Workshop inventory changed')
  for (const file of pack.files) assert(read(file).equals(readFileSync('public/' + file)), 'Changed workshop media ' + file)
  assert(JSON.parse(pack.manifest).entries.every(e => catalog.examples.some(row => row.entry === e.entry)))
  for (const file of pack.files) previews.add(file)
  expected.push('dove/index.html','library/workshops.json')
}
expected.push(...previews)
const expectedCovers = [
  ...(figure ? ['bane-800', 'bane-1600'] : []),
  'aurelian-800', 'aurelian-1600', 'tides-800', 'tides-1600', 'tides-2304',
  'gate-960', 'clock-960', 'pump-960', 'port-960', 'saltline-800', 'saltline-1600',
  'dove-800', 'dove-1600',
  ...['ski-sim-800', 'ski-sim-1600', 'rough-house-800', 'rough-house-1600', 'objekt-62-800', 'objekt-62-1600', 'sperm-whale-800', 'sperm-whale-1600',
    'plow-empire-800', 'plow-empire-1600', 'mongu-world-800', 'mongu-world-1600'].map(n => 'game-' + n),
]
expected.push('stills/greenware-social.jpg')
for (const cover of expectedCovers) expected.push('stills/' + cover + '.webp')
for (const file of expected.filter(f => f.startsWith('identity/') || f.startsWith('stills/')))
  assert(read(file).equals(readFileSync('public/' + file)), 'Stale cover or notice ' + file)

const notices = readText('identity/notices.txt')
for (const name of ['instrument-sans', 'newsreader', 'ibm-plex-mono', 'Three.js', 'Mapbox Earcut', 'Meshoptimizer decoder'])
  assert(notices.includes(name + '\n'), 'Missing notice for ' + name)
assert(notices.includes('Mapbox Earcut 3.0.2'), 'Missing Earcut 3.0.2 version notice')
assert(notices.includes('Copyright (c) 2024, Mapbox'), 'Missing Mapbox Earcut copyright')
assert(notices.includes('Instrukt Labs'), 'Missing Instrukt Labs attribution in notices.txt')
assert(notices.includes('Apache License, Version 2.0'), 'Missing Apache-2.0 notice in notices.txt')
assert(notices.includes('CC0 1.0 Universal'), 'Missing CC0-1.0 notice in notices.txt')
assert(notices.includes('Saltline town with its characters Redline and Afterglow'), 'Missing Saltline art terms in notices.txt')
assert(notices.includes('Dove Wash with its Kestrel motorcycle'), 'Missing Dove Wash art terms in notices.txt')
if (figure) {
  assert(/fan art of a third-party character/i.test(notices), 'Missing Bane fan-art notice in notices.txt')
  assert(notices.includes('excluded from CC0-1.0 and Apache-2.0'), 'Missing Bane license exclusion in notices.txt')
}

const authoredJsChunks = []
const uiJsChunks = []
const expectedAssets = [
  ...(figure ? ['actor'] : []),
  // Bane's scene shares these with Dove Wash and the example pages. Without him they are folded into the pages.
  ...(workshops && figure ? ['character-passes', 'dove-figure', 'figure.model', 'collections'] : []),
  ...(workshops ? ['dove', 'dove:css', 'model-bytes', 'thumb-stick',
    'GLTFLoader', 'three.module'] : ['meshopt_decoder.module']),
  // Saltline and the crowd share the WebGPU build of three.js, and every page shares its core. Saltline's motion data is one file per character.
  'three.webgpu', 'three.core', 'crowd', 'crowd:css', 'faces:webp', 'garments:webp',
  'saltline', 'saltline:css', 'prepare.worker', 'redline:json', 'afterglow:json',
  // The example pages share one script and the index.
  'availability', 'examples', 'examples:css', 'example-model', 'OrbitControls', 'modulepreload-polyfill', 'preload-helper', 'works', 'transfer',
  'code', 'flight', 'graphics', 'index', 'library', 'sample', 'tides', 'ui', 'viewer',
  'code:css', 'index:css', 'ui:css',
  'instrument-sans-latin-wght-normal:woff2',
  'newsreader-latin-standard-italic:woff2',
  'ibm-plex-mono-latin-500-normal:woff2',
]
for (const name of new Set(expectedAssets)) {
  const [base, extension = 'js'] = name.split(':')
  const matches = files.filter(f => new RegExp('^assets/' + base.replace('.', '\\.') + '-[a-zA-Z0-9_-]{8}\\.' + extension + '$').test(f))
  assert.equal(matches.length, expectedAssets.filter(n => n === name).length, 'Review the asset list for ' + name)
  expected.push(...matches)
  if (extension === 'js' && !['three.webgpu', 'three.core', ...(workshops ? ['three.module'] : ['graphics', 'meshopt_decoder.module'])].includes(base)) {
    authoredJsChunks.push(...matches)
    // Three.js Raycaster contains a level selection API key. The loader is vendor code.
    if (!['tides', 'flight', 'actor', 'GLTFLoader', 'saltline'].includes(base)) uiJsChunks.push(...matches)
  }
}
assert.match(readText(expected.find(f => /^assets\/modulepreload-polyfill-[a-zA-Z0-9_-]{8}\.js$/.test(f))), /relList.*modulepreload/, 'Missing modulepreload polyfill')

// Strict no-leak checks across every emitted text artifact (including full /home/<user>/ paths and emails).
const leakPattern = /sourceMappingURL=|file:\/\/\/|[a-z]:[\\/]+Users[\\/]|\/(?:home|Users)\/[^/\r\n]+\/|\/\.local\/|projects[\\/]bane|evidence[\\/]M1-10|fixtures[\\/]trial|studies[\\/]reduce|studies[\\/]finish21|\b[a-z0-9._%+-]+@[a-z0-9.-]+\.[a-z]{2,}\b/i
const allTextFiles = files.filter(f => /\.(html|css|js|svg|txt|json|xml|md)$/.test(f))
for (const file of allTextFiles) {
  assert.doesNotMatch(readText(file), leakPattern, 'Leak detected in ' + file)
}

// Complete character isolation check when GREENWARE_SITE_FIGURE=0.
if (!figure) {
  const figureLeak = /\bBane\b|figure-[a-f0-9]{12}\.glb|character rig/i
  for (const file of allTextFiles) {
    assert.doesNotMatch(readText(file), figureLeak, 'Unexpected character reference with figure=0 in ' + file)
  }
}

// Truthful preview wording and plain-words checks across all authored site content and authored JS bundles.
const authoredTextFiles = [
  'examples/index.html', 'gallery/index.html', 'saltline/index.html', 'crowd/index.html', ...(workshops ? ['dove/index.html'] : []),
  'index.html', '404.html', 'robots.txt', 'sitemap.xml', 'llms.txt', 'examples-index.v1.json',
  'docs/index.html', 'docs.md',
  'code/index.html', 'code.md',
  ...slugs.flatMap(slug => [`code/${slug}/index.html`, `code/${slug}.md`]),
]
const stale = /private[- ]preview|supplied (?:preview |portable )?wheel|package name is reserved|private (?:repository )?access|greenware-0\.0\.0|not live yet/i
const copyGuard = released() ? /\bLODs?\b/i : /pip install greenware|\bopen[\s-]source\b|\bLODs?\b/i
const jsClaimGuard = released() ? stale : /pip install greenware|\bopen[\s-]source\b/i
for (const file of authoredTextFiles) {
  const text = readText(file)
  if (released()) assert.doesNotMatch(text, stale, 'Stale preview claim in ' + file)
  assert.doesNotMatch(text, copyGuard, 'Premature claim or banned jargon in ' + file)
  assert.doesNotMatch(text, /<!--(?:HEAD_SEO|INSTALL_[A-Z_]+|STATIC_[A-Z_]+)-->|<i data-icon=/, 'Unreplaced template token in ' + file)
}
for (const file of authoredJsChunks) {
  assert.doesNotMatch(readText(file), jsClaimGuard, 'Premature claim in JS chunk ' + file)
}
for (const file of uiJsChunks) {
  assert.doesNotMatch(readText(file), copyGuard, 'Premature claim or banned jargon in UI JS chunk ' + file)
}

// Validate robots.txt and sitemap.xml against indexable variant.
const robots = readText('robots.txt')
if (indexable) {
  assert.equal(robots, `User-agent: *\nAllow: /\n\nSitemap: ${ORIGIN}/sitemap.xml\n`)
} else {
  assert.equal(robots, 'User-agent: *\nDisallow: /\n')
}
const sitemap = readText('sitemap.xml')
const expectedUrls = [`${ORIGIN}/`, `${ORIGIN}/docs/`, `${ORIGIN}/code/`, ...slugs.map(s => `${ORIGIN}/code/${s}/`),
  ...sitePages(workshops).map(page => `${ORIGIN}/${page}/`)]
const actualLocs = [...sitemap.matchAll(/<loc>([^<]+)<\/loc>/g)].map(m => m[1])
assert.deepEqual(actualLocs, expectedUrls, 'Unexpected sitemap URLs')
assert(!sitemap.includes('404.html'), '404.html must not appear in sitemap.xml')

// Validate every canonical HTML page (unique title, canonical, robots, OG/Twitter, valid JSON-LD, no external subresources).
const canonicalPages = [
  { file: 'index.html', url: `${ORIGIN}/`, expectType: 'CollectionPage' },
  { file: 'docs/index.html', url: `${ORIGIN}/docs/`, expectType: 'TechArticle' },
  { file: 'code/index.html', url: `${ORIGIN}/code/`, expectType: 'CollectionPage' },
  ...slugs.map(slug => ({ file: `code/${slug}/index.html`, url: `${ORIGIN}/code/${slug}/`, expectType: 'SoftwareSourceCode' })),
  ...sitePages(workshops).map(page => ({ file: `${page}/index.html`, url: `${ORIGIN}/${page}/`,
    expectType: page === 'gallery' || page === 'examples' ? 'CollectionPage' : 'WebPage' })),
]
const seenTitles = new Set()
const seenCanonicals = new Set()
const expectedRobotsContent = indexable ? 'index, follow' : 'noindex, nofollow'
for (const page of canonicalPages) {
  const html = readText(page.file)
  const title = html.match(/<title>([^<]+)<\/title>/)?.[1]
  assert(title && !seenTitles.has(title), 'Duplicate or missing <title> in ' + page.file)
  seenTitles.add(title)

  const canonical = html.match(/<link rel="canonical" href="([^"]+)"/)?.[1]
  assert.equal(canonical, page.url, 'Wrong canonical in ' + page.file)
  assert(!seenCanonicals.has(canonical), 'Duplicate canonical ' + canonical)
  seenCanonicals.add(canonical)

  assert(html.includes(`<meta name="robots" content="${expectedRobotsContent}" />`), 'Wrong robots meta in ' + page.file)
  assert(html.includes('<meta name="description" content="'), 'Missing meta description in ' + page.file)
  assert(html.includes(`<meta property="og:url" content="${page.url}" />`), 'Missing og:url in ' + page.file)
  assert(html.includes('<meta property="og:image" content="https://greenware.dev/stills/'), 'Missing og:image in ' + page.file)
  const card = 'stills/greenware-social.jpg'
  for (const field of ['property="og:image"', 'name="twitter:image"']) {
    assert.equal(html.split(field).length, 2)
    assert(html.includes(`${field} content="${ORIGIN}/${card}"`), 'Incorrect share card on ' + page.file)
  }
  assert(html.includes('property="og:image:width" content="1200"') && html.includes('property="og:image:height" content="630"'))
  const jpeg = read(card)
  const frame = jpeg.indexOf(Buffer.from([0xff, 0xc0]))
  assert(frame > 0 && jpeg.readUInt16BE(frame+5) === 630 && jpeg.readUInt16BE(frame+7) === 1200)
  assert(html.includes('<meta name="twitter:card" content="summary_large_image" />'), 'Missing twitter:card in ' + page.file)
  assert(html.includes('<link rel="icon" '), 'Missing favicon in ' + page.file)
  assert(html.includes('Instrukt Labs'), 'Missing Instrukt Labs branding in ' + page.file)

  // No external subresources (stylesheets, scripts, images) — site must work completely offline.
  assert.doesNotMatch(html, /<(?:script|img|iframe)[^>]+src="https?:\/\//i, 'External src subresource in ' + page.file)
  assert.doesNotMatch(html, /<link[^>]+rel="stylesheet"[^>]+href="https?:\/\//i, 'External stylesheet in ' + page.file)

  const ldMatches = [...html.matchAll(/<script type="application\/ld\+json">([\s\S]*?)<\/script>/g)]
  assert.equal(ldMatches.length, 1, 'Expected exactly one JSON-LD block in ' + page.file)
  const ld = JSON.parse(ldMatches[0][1])
  const nodes = Array.isArray(ld['@graph']) ? ld['@graph'] : [ld]
  assert(nodes.some(n => n['@type'] === page.expectType), `Missing ${page.expectType} JSON-LD in ${page.file}`)
  for (const node of nodes) {
    if (String(node.name || '').toLowerCase().includes('bane')) {
      assert.equal(node.license, undefined, 'Bane JSON-LD entry must not claim a CC0 or Apache license')
    }
  }
}

// Validate 404.html (noindex, no canonical, helpful navigation).
const notFoundHtml = readText('404.html')
assert(notFoundHtml.includes('<meta name="robots" content="noindex, nofollow" />'), '404.html must be noindex')
assert(!notFoundHtml.includes('rel="canonical"'), '404.html must not declare a canonical URL')
assert(notFoundHtml.includes('href="/"') && notFoundHtml.includes('href="/code/"'), '404.html missing home/code links')

// Validate that the Pump Vault page carries the fan-art notice and points to his example.
const vaultHtml = readText('code/pumpvault/index.html')
assert(vaultHtml.includes('examples/pumpvault/pumpvault.scene.gw.py'), 'Pump Vault page missing environment source')
if (figure) {
  assert(/fan art of a third-party character/i.test(vaultHtml), 'Pump Vault page missing Bane fan-art notice')
  assert(vaultHtml.includes('Excluded from CC0-1.0 and Apache-2.0'), 'Pump Vault page missing Bane license exclusion')
  assert(vaultHtml.includes('example:bane'), 'Pump Vault page missing the character example')
}

// Validate llms.txt and examples-index.v1.json, plus live source excerpt drift verification.
const llms = readText('llms.txt')
assert(llms.includes(`${ORIGIN}/examples-index.v1.json`), 'llms.txt missing examples-index.v1.json link')
assert(llms.includes(`${ORIGIN}/code/`), 'llms.txt missing /code/ link')
assert(llms.includes('Instrukt Labs'), 'llms.txt missing Instrukt Labs')
assert(llms.includes('Roblox Studio runs on Windows and macOS only (not Linux)'), 'llms.txt missing Roblox OS caveat')
assert(llms.includes('greenware importers --sbox <bundle>'), 'llms.txt missing <bundle> arg for --sbox')
if (figure) assert(/fan art of a third-party character/i.test(llms), 'llms.txt missing Bane fan-art notice')

const examplesApi = JSON.parse(readText('examples-index.v1.json'))
const sourceIndex = shownExamples(readExampleIndex(), figure)
assert.equal(examplesApi.schema, 'greenware.examples-index.v1')
const expectedVersion = readFileSync(new URL('../../pyproject.toml', import.meta.url), 'utf8').match(/^version\s*=\s*"([^"]+)"/m)[1]
assert.equal(examplesApi.version, expectedVersion)
if (released()) assert(readText('index.html').includes(`Greenware ${expectedVersion} from PyPI`))
assert.equal(examplesApi.publisher, 'Instrukt Labs')
assert.equal(examplesApi.releaseStatus, released() ? 'published' : 'private-preview')
assert.equal(examplesApi.licensing.blenderAddon, 'GPL-3.0-or-later')
for (const page of ['index.html', 'code/index.html', 'llms.txt']) {
  assert(readText(page).includes(released() ? 'python -m pip install greenware' : `./wheels/greenware-${expectedVersion}-py3-none-any.whl`), page)
}
assert.equal(examplesApi.examples.length, sourceIndex.examples.length, 'examples-index.v1.json count mismatch')
// A command that the installable version cannot run must not be offered.
for (const row of examplesApi.examples)
  assert.equal(row.copyCommand === null, unreleased(expectedVersion).includes(row.entry.split('/')[1]), row.id)
for (const page of files.filter(f => /\.(html|md|txt)$/.test(f)))
  for (const name of unreleased(expectedVersion)) assert(!readText(page).includes('--copy example:' + name), page + ' offers ' + name)
const cc0Downloads = examplesApi.downloads.filter(d => d.license === 'CC0-1.0')
assert.equal(cc0Downloads.length, 5, 'Expected exactly 5 CC0-1.0 original showcase downloads')
if (figure) {
  const baneEntry = examplesApi.downloads.find(d => d.id === 'figure')
  assert(baneEntry && baneEntry.fanArt === true && baneEntry.license === null && baneEntry.sourceAvailable === true)
  assert(examplesApi.licensing.exclusions[0].startsWith('Bane (Pump Vault character): '))
}

// Live source excerpt drift check against ../examples/
const liveWalkthroughs = loadWalkthroughs({ figure })
assert.equal(examplesApi.walkthroughs.length, liveWalkthroughs.length)
for (const w of liveWalkthroughs) {
  const apiW = examplesApi.walkthroughs.find(item => item.slug === w.slug)
  assert(apiW, 'Missing walkthrough in examples-index.v1.json: ' + w.slug)
  assert.deepEqual(
    apiW.excerpts,
    w.excerpts.map(ex => ({ file: 'examples/' + ex.file, startLine: ex.start, endLine: ex.end, sha256: ex.sha256 })),
    'Excerpt hash drift for ' + w.slug,
  )
  const md = readText(`code/${w.slug}.md`)
  for (const ex of w.excerpts) assert(md.includes(ex.text), `Markdown mirror missing excerpt ${ex.file} in code/${w.slug}.md`)
}

// Validate every staged GLB binary, gzip stream, digest, triangle/primitive/clip/joint count and no-leak rule.
let raw = 0, packed = 0
const expectedModels = [...(figure ? ['figure'] : []), 'vault', 'tides', 'aurelian', 'dock', 'sparse', 'saltline', 'redline', 'afterglow', ...(workshops ? ['wash', 'runoff'] : [])]
for (const key of expectedModels) {
  const item = record('src/data/' + key + '.model.json')
  assert.match(item.sha256, /^[a-f0-9]{64}$/)
  assert.equal(item.file, key + '-' + item.sha256.slice(0, 12) + '.glb')
  const file = 'models/' + item.file
  expected.push(file, file + '.gz')
  const buf = read(file)
  const compressed = read(file + '.gz')
  assert.equal(digest(buf), item.sha256)
  assert.equal(buf.length, item.bytes)
  assert(gunzipSync(compressed, { maxOutputLength: buf.length }).equals(buf), 'Invalid compressed model ' + key)
  raw += buf.length
  packed += compressed.length
  assert.equal(buf.toString('ascii', 0, 4), 'glTF')
  assert.equal(buf.readUInt32LE(4), 2)
  assert.equal(buf.readUInt32LE(8), buf.length)
  assert.equal(buf.toString('ascii', 16, 20), 'JSON')
  const text = buf.toString('utf8', 20, 20 + buf.readUInt32LE(12))
  assert.doesNotMatch(text, /"extras"\s*:|"uri"\s*:|\.gw\.py|[a-z]:[\\/]+Users[\\/]|file:\/\/\//i, key)
  assert.doesNotMatch(text, leakPattern, 'Private string in GLB ' + key)
  const gltf = JSON.parse(text)
  const parts = gltf.nodes.flatMap(n => n.mesh === undefined ? [] : gltf.meshes[n.mesh].primitives)
  assert.equal(parts.length, item.primitives)
  assert(parts.every(p => (p.mode ?? 4) === 4))
  assert.equal(parts.reduce((sum, p) => sum + gltf.accessors[p.indices].count, 0) / 3, item.triangles)
  assert.deepEqual((gltf.animations ?? []).map(a => a.name), item.clips)
  assert.equal(new Set((gltf.skins ?? []).flatMap(s => s.joints)).size, item.joints)
}

// The crowd keeps its own notes in the file: who is who, and where the joints are. Nothing else may come along.
const crowd = record('src/data/crowd.json')
for (const [kind, { file, bytes, sha256 }] of Object.entries(crowd)) {
  assert.match(sha256, /^[a-f0-9]{64}$/)
  assert.equal(file, 'crowd-' + sha256.slice(0, 12) + (kind === 'people' ? '.glb' : '.json'))
  expected.push('models/' + file)
  const buf = read('models/' + file)
  assert.equal(digest(buf), sha256)
  assert.equal(buf.length, bytes)
  raw += buf.length
}
{
  const file = 'models/' + crowd.people.file, buf = read(file), compressed = read(file + '.gz')
  expected.push(file + '.gz')
  assert(gunzipSync(compressed, { maxOutputLength: buf.length }).equals(buf), 'Invalid compressed crowd')
  packed += compressed.length
  assert.equal(buf.toString('ascii', 0, 4), 'glTF')
  assert.equal(buf.readUInt32LE(8), buf.length)
  const text = buf.toString('utf8', 20, 20 + buf.readUInt32LE(12)), gltf = JSON.parse(text)
  assert.doesNotMatch(text, leakPattern, 'Private string in the crowd')
  assert.doesNotMatch(text, /"uri"\s*:|\.gw\.py/, 'The crowd names its sources')
  assert.deepEqual(Object.keys(gltf.extras), ['crowd'])
  const looks = new Set(gltf.extras.crowd.people.map(p => p.name)), placed = JSON.parse(readText('models/' + crowd.places.file))
  assert(placed.people.length >= 1000 && placed.people.every(p => looks.has(p.look)), 'The crowd and its places do not match')
  for (const kind of ['faces', 'garments']) { // the sheets in the repository, unchanged
    const shown = files.find(f => f.startsWith('assets/' + kind + '-') && f.endsWith('.webp'))
    assert(read(shown).equals(readFileSync(`../tools/crowd/pictures/${kind}.webp`)), 'Changed picture sheet ' + kind)
  }
  const sheet = record('../tools/crowd/pictures/faces.json'), allowed = new Set(Object.values(sheet.groups).flat())
  assert(placed.people.every(p => allowed.has(p.face)), 'Somebody wears a face that the sheet leaves out')
}

if (figure && existsSync('.local/film.json')) {
  const film = record('.local/film.json')
  for (const [orientation, tag] of [['landscape', 'wide'], ['portrait', 'tall']]) {
    const { file, frames, sha256 } = film[orientation]
    assert.match(sha256, /^[a-f0-9]{64}$/)
    assert.equal(file, 'greenware-' + tag + '-' + sha256.slice(0, 12) + '.mp4')
    assert(Number.isSafeInteger(frames) && frames > 0, 'Invalid frame count for ' + orientation)
    assert.equal(frames, film.landscape.frames)
    if (flags.has('--require-film')) {
      const { streams } = JSON.parse(execFileSync('ffprobe', [
        '-v', 'error', '-count_frames', '-show_streams', '-of', 'json', 'build/film/' + file,
      ], { encoding: 'utf8' }))
      assert.equal(streams.length, 2)
      const video = streams.find(s => s.codec_type === 'video')
      const audio = streams.find(s => s.codec_type === 'audio')
      assert(video && audio, 'Missing picture or sound in ' + file)
      assert.deepEqual([video.width, video.height], tag === 'wide' ? [1920, 1080] : [1080, 1920])
      assert.equal(video.codec_name, 'h264')
      assert.equal(video.avg_frame_rate, '24/1')
      assert.equal(Number(video.nb_read_frames), 820, 'Expected the 820-frame launch edit in ' + file)
      assert.equal(audio.codec_name, 'aac')
      assert.equal(audio.sample_rate, '48000')
      assert.equal(audio.channels, 2)
      assert(Math.abs(Number(audio.duration) - 820 / 24) < .03)
      assert(Math.abs(Number(video.duration) - 820 / 24) < .001)
      assert.equal(frames, 820, 'Expected the 820-frame launch edit. Check that the ship preview was replaced.')
    }
    assert.equal(digest(read('film/' + file)), sha256)
    expected.push('film/' + file)
  }
  console.log('Both films match the staging record at', film.landscape.frames, 'frames each.')
} else assert(!flags.has('--require-film'), 'No reviewed camera pair staged')

assert.deepEqual(files, expected.sort())
if (flags.has('--cloudflare')) {
  const prepared = '.cloudflare/output/v1/workers/default/assets'
  assert.deepEqual(inventory(prepared), files)
  for (const f of files)
    assert(readFileSync(prepared + '/' + f).equals(read(f)), 'Cloudflare staging differs for ' + f)
  console.log('The local Cloudflare copy is byte-identical.')
}
console.log(
  files.length,
  `files checked (${released() ? 'launch copy' : 'preview copy'}, ${indexable ? 'indexable' : 'noindex'}, figure=${figure ? 'on' : 'off'}).`,
  `${expectedModels.length} GLBs:`, raw, 'bytes on disk,', packed, 'bytes gzipped.',
)
