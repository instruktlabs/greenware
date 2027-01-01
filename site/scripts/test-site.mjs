// Unit and static-generation tests for variant flags, allowlisted excerpt extraction,
// drift detection, Python syntax highlighting, SEO metadata, licensing and no-JS usability.
import assert from 'node:assert/strict'
import { execFileSync } from 'node:child_process'
import { readFileSync } from 'node:fs'
import test from 'node:test'
import { ORIGIN, variant, released } from './variant.mjs'
import {
  ALLOWLIST,
  extractExcerpt,
  highlightPythonLine,
  resolveAllowedExample,
} from './excerpts.mjs'
import {
  BANE_NOTICE,
  MOST_SOURCE,
  NEWS,
  WAITING_NOTE,
  enrichHomeHtml,
  formatAnnotationLines,
  generateStaticAssets,
  loadWalkthroughs,
  printedFiles,
} from './site-pages.mjs'

test('variant flags default to private preview with character included and reject typos', () => {
  assert.deepEqual(variant({}), { indexable: false, figure: true })
  assert.deepEqual(variant({ GREENWARE_SITE_INDEX: '1' }), { indexable: true, figure: true })
  assert.deepEqual(variant({ GREENWARE_SITE_INDEX: '0', GREENWARE_SITE_FIGURE: '0' }), { indexable: false, figure: false })
  assert.throws(() => variant({ GREENWARE_SITE_INDEX: 'true' }), /must be 0 or 1/)
  assert.throws(() => variant({ GREENWARE_SITE_FIGURE: 'yes' }), /must be 0 or 1/)
})

test('source allowlist rejects private paths, traversal and unlisted examples', () => {
  for (const bad of [
    '../projects/bane/face.py',
    'aurelian/../pumpvault/survey.py',
    'trailstop/bench.gw.py',
    '/etc/passwd',
    'pumpvault/bane.py',
  ]) {
    assert.throws(() => resolveAllowedExample(bad), /Refused to read non-allowlisted/)
  }
  for (const allowed of ALLOWLIST) {
    assert(!allowed.includes('..') && !allowed.toLowerCase().includes('bane'))
    assert.ok(resolveAllowedExample(allowed))
  }
})

test('extractExcerpt detects line-range, edge-line, anchor and annotation drift', () => {
  const valid = {
    file: 'aurelian/aurelian.gw.py',
    start: 11,
    end: 16,
    firstLine: 'arches = 6',
    lastLine: '}',
    mustContain: ['declare.whole(arches, 3, 6'],
    highlight: [11, 15],
    annotations: [
      { lines: [11, 15], text: 'Default arch count.' },
      { range: [12, 16], text: 'Declared parameter dictionary.' },
    ],
  }
  const ok = extractExcerpt(valid)
  assert.equal(ok.lines.length, 6)
  assert.match(ok.sha256, /^[a-f0-9]{64}$/)
  assert.equal(ok.rangeLabel, 'L11\u2013L16')
  assert.equal(ok.githubAnchor, '#L11-L16')
  assert(ok.html.includes('code-line is-hl'))
  assert(ok.html.includes('<span class="ln" aria-hidden="true">11</span>'))
  assert.equal(formatAnnotationLines({ lines: [11, 15] }), 'L11, L15')
  assert.equal(formatAnnotationLines({ range: [12, 16] }), 'L12\u2013L16')

  assert.throws(() => extractExcerpt({ ...valid, firstLine: 'arches = 3' }), /Source drift/)
  assert.throws(() => extractExcerpt({ ...valid, lastLine: 'pass' }), /Source drift/)
  assert.throws(() => extractExcerpt({ ...valid, mustContain: ['nonexistent_symbol'] }), /missing expected anchor/)
  assert.throws(() => extractExcerpt({ ...valid, end: 9999 }), /out of bounds/)
  assert.throws(() => extractExcerpt({ ...valid, highlight: [10] }), /Highlight line 10 out of range/)
  assert.throws(() => extractExcerpt({ ...valid, annotations: [{ lines: [99], text: 'bad' }] }), /Annotation line 99 out of range/)
  assert.throws(() => extractExcerpt({ ...valid, annotations: [{ range: [15, 12], text: 'reversed' }] }), /Invalid annotation range/)
})

test('highlightPythonLine tokenizes keywords, strings, decimals, comments and escapes HTML', () => {
  const rendered = highlightPythonLine('def gallery(x=12., y=.58): # a < b & "c"')
  assert(rendered.includes('<span class="tok-kw">def</span>'))
  assert(rendered.includes('<span class="tok-fn">gallery</span>'))
  assert(rendered.includes('<span class="tok-num">12.</span>'))
  assert(rendered.includes('<span class="tok-num">.58</span>'))
  assert(rendered.includes('<span class="tok-com"># a &lt; b &amp; &quot;c&quot;</span>'))
  assert(!rendered.includes('< b'))
})

test('all six walkthroughs extract cleanly from real examples with zero drift and accurate counts', () => {
  const list = loadWalkthroughs({ figure: true })
  assert.deepEqual(list.map(w => w.slug), ['aurelian', 'berth', 'gallery', 'pumpvault', 'saltline', 'dove'])
  for (const w of list) {
    assert(w.excerpts.length >= 3, `Expected >= 3 excerpts for ${w.slug}`)
    for (const ex of w.excerpts) {
      assert(ex.text.length > 0 && ex.html.includes('class="lc"'))
    }
  }
  const gallery = list.find(w => w.slug === 'gallery')
  assert(gallery.edit.fixed[0].includes('126 architectural placements'))
  assert(gallery.edit.fixed[0].includes('15 architectural models'))
  const pumpvault = list.find(w => w.slug === 'pumpvault')
  assert.equal(pumpvault.edit.parameter, 'SPILLWAYS / OVERFLOWS')
  assert.equal(list.find(w => w.slug === 'saltline').edit.parameter, 'WEST_HOUSES')
  assert.equal(list.find(w => w.slug === 'dove').edit.parameter, 'runoff')
})

const pageFiles = { indexable: true, figure: true, cssFiles: ['/test.css'], jsFile: '/test.js' }

test('Saltline teaches the house list, prints its town and links the files too long to print', () => {
  const { files, walkthroughs } = generateStaticAssets(pageFiles)
  const w = walkthroughs.find(item => item.slug === 'saltline')
  const html = files.get('code/saltline/index.html')
  assert(html.includes('href="/saltline/"') && html.includes('href="/gallery/#item/example%3Asaltline"'))
  assert(html.includes('greenware examples --copy example:saltline --out programs'))
  assert(html.includes('711,285') && html.includes('150,361') && html.includes('137,481'))
  // The site's compact copies need its own player, so the page offers no download of them.
  assert(!html.includes('Download GLB') && !html.includes('/models/'))
  // The letters that the page tells a reader to change.
  const layout = readFileSync(new URL('../../examples/saltline/layout.py', import.meta.url), 'utf8')
  const west = layout.match(/^WEST_HOUSES = "([a-z]+)"/m)[1], east = layout.match(/^EAST_HOUSES = "([a-z]+)"/m)[1]
  const widthOf = kind => Number(layout.match(new RegExp(`"${kind}": \\(([\\d.]+), (\\d)`))[1])
  assert.deepEqual([west[7], west[8], west.length, east.length], ['h', 'g', 29, 33])
  assert.equal(widthOf('g'), widthOf('i'))
  assert.notEqual(widthOf('h'), widthOf('i'))

  const names = w.linked.map(f => f.file)
  for (const data of ['redline_clothing.py', 'afterglow_clothing.py']) assert(names.includes(data))
  for (const { file } of w.excerpts) assert(!names.includes(file.split('/')[1]), file + ' is quoted, so it is printed')
  assert(w.sources.reduce((sum, f) => sum + f.text.length, 0) <= MOST_SOURCE)
  const longest = Buffer.byteLength(files.get('code/gallery/index.html'))
  assert(Buffer.byteLength(html) < longest * 1.15, 'Saltline should stay near the longest earlier page')
})

test('a page drops its longest files first and never one that it quotes', () => {
  const files = [['a.py', 50], ['b.py', 40], ['c.py', 30], ['d.py', 20]].map(([file, length]) => ({ file, length }))
  assert.deepEqual([...printedFiles(files, new Set(), 140)], ['a.py', 'b.py', 'c.py', 'd.py'])
  assert.deepEqual([...printedFiles(files, new Set(), 95)], ['b.py', 'c.py', 'd.py'])
  assert.deepEqual([...printedFiles(files, new Set(['a.py']), 95)], ['a.py', 'd.py'])
  for (const w of loadWalkthroughs()) assert.equal(w.linked.length > 0, w.slug === 'saltline', w.slug)
})

test('Dove Wash teaches runoff and links to the ride only in a build that has it', () => {
  for (const workshops of [false, true]) {
    const { files } = generateStaticAssets({ ...pageFiles, workshops })
    const html = files.get('code/dove/index.html')
    for (const link of ['href="/dove/"', 'href="/gallery/#item/example%3Adove"']) {
      assert.equal(html.includes(link), workshops, link)
      assert.equal(files.get('code/index.html').includes(link), workshops && link === 'href="/dove/"', link)
    }
    assert.equal(files.get('code/dove.md').includes('/gallery/#item/example%3Adove'), workshops)
    assert(html.includes('--params &#39;{&quot;runoff&quot;:1}&#39;') || html.includes(`--params '{&quot;runoff&quot;:1}'`))
    assert(html.includes('1,978,072') && html.includes('1,986,820'))
    assert(!html.includes('Download GLB') && !html.includes('/models/'))
    // The scene has neither. The page must say that they build on their own.
    const scene = readFileSync(new URL('../../examples/dove/dove.scene.gw.py', import.meta.url), 'utf8')
    assert.doesNotMatch(scene, /kestrel|trestle/)
    assert(html.includes('The Kestrel motorcycle and the steel bridge build on their own'))
  }
})

test('a workshop that the released package lacks offers GitHub and never a copy command', () => {
  const client = readFileSync(new URL('../src/availability.ts', import.meta.url), 'utf8')
  assert(client.includes(`'${WAITING_NOTE}'`), 'Both waiting notes should read the same')
  // The list is read once when the module loads, so ask a new process.
  const script = `
    import { generateStaticAssets, waiting } from ${JSON.stringify(new URL('./site-pages.mjs', import.meta.url).href)}
    const { files } = generateStaticAssets({ released: true, indexable: true, figure: true, cssFiles: ['/test.css'], jsFile: '/test.js' })
    const kept = [...files].filter(([name]) => /^(code|llms|examples-index)/.test(name))
    process.stdout.write(JSON.stringify({ waiting, files: kept }))`
  const out = execFileSync(process.execPath, ['--input-type=module', '-e', script],
    { env: { ...process.env, GREENWARE_SITE_RELEASED: '1' }, encoding: 'utf8', maxBuffer: 64 * 1024 * 1024 })
  const { waiting, files } = JSON.parse(out), pages = new Map(files)
  const rows = JSON.parse(pages.get('examples-index.v1.json')).walkthroughs
  for (const slug of ['saltline', 'dove']) {
    const late = waiting.includes(slug)
    const command = '--copy example:' + slug
    for (const [name, text] of pages) if (late) assert(!text.includes(command), name + ' offers ' + slug)
    for (const name of [`code/${slug}/index.html`, `code/${slug}.md`]) {
      assert.equal(pages.get(name).includes(WAITING_NOTE), late, name)
      assert.equal(pages.get(name).includes(command), !late, name)
      assert(pages.get(name).includes('https://github.com/instruktlabs/greenware/tree/main/examples/' + slug))
    }
    const row = rows.find(r => r.slug === slug)
    assert.equal(row.copyCommand === null, late)
    assert.equal(Boolean(row.sourceUrl), late)
  }
  assert(pages.get('code/aurelian/index.html').includes('--copy example:aurelian'))
})

test('static generation produces no-JS usable HTML, SEO metadata, JSON-LD, llms.txt and examples index', () => {
  const rawHome = readFileSync(new URL('../index.html', import.meta.url), 'utf8')
  const previewHome = enrichHomeHtml(rawHome, { indexable: false, figure: true })
  const prodHome = enrichHomeHtml(rawHome, { indexable: true, figure: true })
  const noFigureHome = enrichHomeHtml(rawHome, { indexable: true, figure: false })

  assert(previewHome.includes('<meta name="robots" content="noindex, nofollow" />'))
  assert(prodHome.includes('<meta name="robots" content="index, follow" />'))
  assert(previewHome.includes(`<link rel="canonical" href="${ORIGIN}/" />`))
  assert(previewHome.includes('href="/code/aurelian/"'))
  assert(previewHome.includes('href="/code/gallery/"'))
  assert(previewHome.includes('href="/code/pumpvault/"'))
  assert(previewHome.includes('CC0-1.0'))
  assert(previewHome.includes('CONTRIBUTING.md'))
  assert(previewHome.includes('class="license-note fanart"'))
  assert(previewHome.includes('aria-label="Download The Pump Vault environment GLB (CC0-1.0)"'))
  assert(previewHome.includes('01 / 04'))
  assert(!previewHome.includes('<!--STATIC_'))
  assert(!previewHome.includes('<i data-icon='))

  // figure=0 homepage must have zero Bane or character-rig copy and accurate 01 / 03 counter.
  assert(noFigureHome.includes('01 / 03'))
  assert(!/\bBane\b|character rig/i.test(noFigureHome))

  const preview = generateStaticAssets({
    indexable: false,
    figure: true,
    cssFiles: ['/assets/ui-00000000.css', '/assets/code-00000000.css'],
    jsFile: '/assets/code-00000000.js',
  })
  assert.equal(preview.files.get('robots.txt'), 'User-agent: *\nDisallow: /\n')
  const aurelianHtml = preview.files.get('code/aurelian/index.html')
  assert(aurelianHtml.includes('noindex, nofollow'))
  assert(aurelianHtml.includes('196,964'))
  assert(aurelianHtml.includes('183,416'))
  assert(aurelianHtml.includes('arches = '))
  assert(aurelianHtml.includes('L23\u2013L27'))
  assert(aurelianHtml.includes('data-copy-kind="Code"'))
  assert(aurelianHtml.includes('data-copy-kind="Command"'))
  assert(aurelianHtml.includes('class="copy-btn" hidden data-copy-text='))

  const codeIndexHtml = preview.files.get('code/index.html')
  assert(codeIndexHtml.includes('Scene has Bane fan art'))
  assert(!codeIndexHtml.includes('the The Pump Vault'))

  const vaultHtml = preview.files.get('code/pumpvault/index.html')
  assert(vaultHtml.includes(BANE_NOTICE))
  assert(vaultHtml.includes('example:bane'))
  assert(preview.files.get('404.html').includes('noindex, nofollow'))
  assert(!preview.files.get('404.html').includes('rel="canonical"'))

  const prod = generateStaticAssets({
    indexable: true,
    figure: true,
    cssFiles: ['/assets/ui-00000000.css', '/assets/code-00000000.css'],
    jsFile: '/assets/code-00000000.js',
  })
  assert.equal(prod.files.get('robots.txt'), `User-agent: *\nAllow: /\n\nSitemap: ${ORIGIN}/sitemap.xml\n`)
  assert(prod.files.get('code/index.html').includes('<meta name="robots" content="index, follow" />'))

  const api = JSON.parse(prod.files.get('examples-index.v1.json'))
  assert.equal(api.schema, 'greenware.examples-index.v1')
  assert.equal(api.downloads.filter(d => d.license === 'CC0-1.0').length, 5)
  assert(api.licensing.exclusions[0].startsWith('Bane (Pump Vault character): '))
  const figureItem = api.downloads.find(d => d.id === 'figure')
  assert.equal(figureItem.license, null)
  assert.equal(figureItem.fanArt, true)
  assert.equal(figureItem.sourceAvailable, true)

  // figure=0 cleanly omits Bane from all generated files.
  const noFigure = generateStaticAssets({
    indexable: true,
    figure: false,
    cssFiles: ['/assets/ui-00000000.css', '/assets/code-00000000.css'],
    jsFile: '/assets/code-00000000.js',
  })
  for (const [name, content] of noFigure.files) {
    assert(!/\bBane\b/i.test(content), `Unexpected Bane mention with figure=0 in ${name}`)
  }
  assert.equal(JSON.parse(noFigure.files.get('examples-index.v1.json')).downloads.length, 5)
})

test('the newest release is described with links that lead somewhere', () => {
  const heading = line => line.replace(/^#+ /, '').trim().toLowerCase().replace(/[^\w\- ]/g, '').replaceAll(' ', '-')
  for (const { doc } of [...NEWS.items, NEWS.before]) {
    if (!doc) continue
    const [file, anchor] = doc.split('#')
    const text = readFileSync(new URL('../../docs/' + file, import.meta.url), 'utf8')
    if (anchor) assert(text.split(/\r?\n/).filter(l => l.startsWith('#')).some(l => heading(l) === anchor), doc)
  }
  const home = enrichHomeHtml(readFileSync(new URL('../index.html', import.meta.url), 'utf8'),
    { released: true, indexable: true, figure: true })
  assert(home.includes('New in ' + NEWS.version) && !home.includes('<!--'), 'every mark in the page is filled')
  for (const { title } of NEWS.items) assert(home.includes(`<h3>${title}</h3>`), title)
})

test('launch copy is explicit, independent of robots, and consistent without scripts', () => {
  assert.equal(released({}), false)
  assert.equal(released({ GREENWARE_SITE_INDEX: '1' }), false)
  assert.equal(released({ GREENWARE_SITE_RELEASED: '1' }), true)
  assert.throws(() => released({ GREENWARE_SITE_RELEASED: 'yes' }), /must be 0 or 1/)
  const expectedVersion = readFileSync(new URL('../../pyproject.toml', import.meta.url), 'utf8').match(/^version\s*=\s*"([^"]+)"/m)[1]
  const raw = readFileSync(new URL('../index.html', import.meta.url), 'utf8')
  for (const live of [false, true]) {
    const settings = { released: live, indexable: false, figure: true, cssFiles: ['/test.css'], jsFile: '/test.js' }
    const home = enrichHomeHtml(raw, settings)
    const { files } = generateStaticAssets(settings)
    for (const page of [home,files.get('code/index.html'),files.get('llms.txt')]) {
      assert(page.includes(live ? 'python -m pip install greenware' : `./wheels/greenware-${expectedVersion}-py3-none-any.whl`))
    }
    assert.equal(files.get('robots.txt'), 'User-agent: *\nDisallow: /\n')
    assert.equal(JSON.parse(files.get('examples-index.v1.json')).version, expectedVersion)
    if (live) assert(home.includes(`Greenware ${expectedVersion} from PyPI`))
    assert.equal(JSON.parse(files.get('examples-index.v1.json')).releaseStatus, live ? 'published' : 'private-preview')
    if (live) for (const text of [home, ...files.values()]) {
      assert.doesNotMatch(text, /private[- ]preview|supplied (?:preview |portable )?wheel|package name is reserved|private (?:repository )?access|greenware-0\.0\.0/i)
    }
  }
})

test('locked mouse preserves small turns and cancels a reversal in the same frame', async () => {
  const { lockedLook } = await import('../src/controls.ts')
  const m = lockedLook()
  for (let i = 0; i < 5; i++) m.push(4, -2, 800)
  assert.deepEqual(m.take(1 / 60), { x: .05, y: -.025 })
  m.push(-25, 15, 800)
  m.push(25, -15, 800)
  assert.deepEqual(m.take(1 / 60), { x: 0, y: 0 })
})

test('locked mouse rejects a warp and bounds a stalled draw without drifting', async () => {
  const { lockedLook } = await import('../src/controls.ts')
  const m = lockedLook()
  m.push(400, -15, 900)
  m.push(NaN, 0, 900)
  assert.deepEqual(m.take(.05), { x: 0, y: 0 })
  for (let i = 0; i < 90; i++) m.push(10, 10, 900)
  for (let i = 0; i < 2; i++) {
    const step = m.take(.05)
    assert.ok(step.x > 0 && step.x === step.y && Math.hypot(step.x, step.y) <= .220001)
  }
  assert.deepEqual(m.take(.05), { x: 0, y: 0 })
  m.push(150, 0, 900)
  m.take(.01)
  m.clear()
  assert.deepEqual(m.take(.01), { x: 0, y: 0 })
})

test('a burst can affect only one additional draw and never resists a reversal', async () => {
  const { lockedLook } = await import('../src/controls.ts')
  const m = lockedLook()
  for (const reverse of [false, true]) {
    for (let i = 0; i < 90; i++) m.push(10, 10, 900)
    m.take(.05)
    m.push(0, 0, 900)
    if (reverse) m.push(-5, -3, 900, .5)
    const step = m.take(1 / 144)
    assert.equal(step.x < 0, reverse)
    assert.deepEqual(m.take(1 / 144), { x: 0, y: 0 })
  }
})

test('raw input falls back on unsupported devices only, respecting cancellation and old browsers', async () => {
  const { requestMouse } = await import('../src/controls.ts')
  for (const mode of ['raw','unsupported','denied','escaped','legacy']) {
    let active = true, legacy = false
    const calls = []
    const request = raw => {
      calls.push(raw)
      if (mode === 'legacy') return
      if (!raw || mode === 'raw') return Promise.resolve()
      if (mode === 'escaped') active = false
      return Promise.reject(new DOMException('test', mode === 'denied' ? 'NotAllowedError' : 'NotSupportedError'))
    }
    const action = requestMouse(request, () => active, () => { legacy = true })
    if (mode === 'denied') await assert.rejects(action, { name: 'NotAllowedError' })
    else await action
    assert.deepEqual(calls, mode === 'unsupported' ? [true,false] : [true])
    assert.equal(legacy, mode === 'legacy')
  }
})

test('locked motion is delivered once and cannot leak across focus, unlock or scene changes', async () => {
  const { controls } = await import('../src/controls.ts')
  const life = new AbortController()
  const doc = Object.assign(new EventTarget(), { querySelectorAll: () => [], pointerLockElement: null })
  const canvas = Object.assign(new EventTarget(), {
    clientWidth: 1600, clientHeight: 900, focus() { doc.activeElement = canvas },
    async requestPointerLock(options) {
      if (options) {
        queueMicrotask(() => doc.dispatchEvent(new Event('pointerlockerror')))
        throw new DOMException('No raw input', 'NotSupportedError')
      }
      doc.pointerLockElement = canvas
      doc.dispatchEvent(new Event('pointerlockchange'))
    },
  })
  const stick = Object.assign(new EventTarget(), {
    querySelector: () => ({ style: {} }), classList: { remove() {} },
  })
  const buttons = Object.assign(new EventTarget(), { querySelectorAll: () => [] })
  doc.exitPointerLock = () => {
    doc.pointerLockElement = null
    queueMicrotask(() => doc.dispatchEvent(new Event('pointerlockchange')))
  }
  globalThis.document = doc
  globalThis.window = new EventTarget()
  try {
    const input = controls(canvas, stick, buttons, life.signal, () => {})
    const gesture = { isTrusted: true, detail: 1, button: 0, pointerType: 'mouse' }
    const move = (x, y) => doc.dispatchEvent(Object.assign(new Event('mousemove'), { movementX: x, movementY: y }))
    input.active(true)
    await input.capture(gesture)
    assert.equal(doc.pointerLockElement, canvas)
    input.sensitivity(.5)
    move(9, 0)
    assert.equal(input.read(.016).dx, .01)
    assert.equal(input.read(.016).dx, 0)
    move(90, 45)
    doc.exitPointerLock()
    assert.equal(input.read(.016).dx, 0)
    await Promise.resolve()
    await input.capture(gesture)
    move(45, 45)
    window.dispatchEvent(new Event('blur'))
    assert.equal(input.read(.016).dy, 0)
    await Promise.resolve()
    await input.capture(gesture)
    life.abort()
    assert.equal(doc.pointerLockElement, null)
    move(60, 0)
    assert.equal(input.read(.016).dx, 0)
    await Promise.resolve()
    const older = new AbortController()
    canvas.requestPointerLock = () => undefined
    const legacy = controls(canvas, stick, buttons, older.signal, () => {})
    legacy.active(true)
    await legacy.capture(gesture)
    older.abort()
    doc.pointerLockElement = canvas
    doc.dispatchEvent(new Event('pointerlockchange'))
    assert.equal(doc.pointerLockElement, null)
  } finally {
    life.abort()
    delete globalThis.document
    delete globalThis.window
  }
})

test('docs and complete file links work in either release mode without scripts', () => {
  for (const live of [false, true]) {
    const { files, walkthroughs } = generateStaticAssets({ released: live, figure: true, indexable: live, cssFiles: [] })
    const docs = files.get('docs/index.html')
    for (const [path, html] of files) {
      if (path.endsWith('.html')) assert.match(html, /<nav aria-label="Main navigation">[^]*?<a class="repo-link" href="https:\/\/github.com\/instruktlabs\/greenware"[^>]*>GitHub /)
    }
    assert.match(docs, /greenware mcp --workspace workshop/)
    assert.match(docs, /greenware picture --bundle out\/bench --clay/)
    assert(files.get('docs.md').includes('gw.build('))
    assert(files.get('llms.txt').includes('/docs.md'))
    assert(files.get('sitemap.xml').includes('/docs/'))
    const index = JSON.parse(files.get('examples-index.v1.json'))
    for (const w of walkthroughs) {
      const html = files.get('code/' + w.slug + '/index.html')
      const listed = index.walkthroughs.find(item => item.slug === w.slug).sources
      assert.deepEqual(listed.map(s => s.file).sort(), w.workshopFiles.filter(f => f.endsWith('.py')).sort())
      assert(w.sources[0].file.endsWith('.gw.py'))
      for (const {file, url} of listed) {
        if (w.linked.some(f => f.file === file)) {
          // Too long to print: a link in place of the text, in the page and in the index.
          assert.equal(url, 'https://github.com/instruktlabs/greenware/blob/main/examples/' + w.workshop + '/' + file)
          assert(html.includes('<a class="inline-link" href="' + url + '"'))
          assert(!html.includes('id="part-' + file.replaceAll('.', '-') + '"'))
          continue
        }
        assert(html.includes('<details class="part" id="' + url.split('#')[1] + '">'))
        const text = readFileSync(resolveAllowedExample(w.workshop + '/' + file), 'utf8').replace(/\r\n/g, '\n')
        assert(html.includes('<pre><code>' + text.split('\n').map(highlightPythonLine).join('\n') + '</code></pre>'))
      }
    }
  }
})
