import './base.css'
import './viewer.css'
import { cinema } from './cinema'
import { downloads } from './files'
import { enginesPanel } from './handover'
import { pick, copy, notify } from './ui'
import { icon, setIcons } from './icons'
import { pages, play } from './collections'
import { works, ids, shotURL, number, mb, type Key } from './works'
import sparse from './data/sparse.model.json'

declare const __FIGURE__: boolean

setIcons()
cinema()
pick('#browse-examples').onclick = async () => {
  try { (await import('./library')).library() }
  catch (err) { console.error(err); notify('Could not open the library. Please reload.') }
}
enginesPanel()
const hero = pick<HTMLButtonElement>('.hero-art .art')
const cover = pick<HTMLImageElement>('#cover')
const name = pick<HTMLButtonElement>('#name')
declare const __STUDIES__: boolean
type Page = { key: string, title: string, type: string, action: string, alt: string, caption: string, license: string, source: string, cover: string, srcset: string }
/** Scenes with a page of their own. They follow the ones that open in the viewer here. */
const hosted: Page[] = [{
  key: 'saltline', title: 'Saltline', type: 'Seaside town', action: 'Play', alt: 'Two fighters in a sunlit street that runs down to a harbour',
  caption: 'Walk, run and spar through a hillside town above a working harbour.', license: 'CC0-1.0 art · Apache-2.0 code',
  source: '/code/saltline/',
  cover: '/stills/saltline-1600.webp', srcset: '/stills/saltline-800.webp 800w, /stills/saltline-1600.webp 1600w',
}, ...(__STUDIES__ ? [{
  key: 'dove', title: 'Dove Wash', type: 'Desert road', action: 'Ride', alt: 'A concrete culvert under a sandstone bank with Joshua trees',
  caption: 'Ride across the steel truss or explore the wash on foot.', license: 'CC0-1.0 art · Apache-2.0 code',
  source: '/code/dove/', cover: '/stills/dove-1600.webp', srcset: '/stills/dove-800.webp 800w, /stills/dove-1600.webp 1600w',
}] : [])]
const featuredCount = ids.length + hosted.length
let featured = 0
pick('#counter').textContent = [1, featuredCount].map(n => String(n).padStart(2,'0')).join(' / ')
function rotate(direction: number) {
  featured = (featured + direction + featuredCount) % featuredCount
  const key = ids[featured]
  const own = hosted[featured - ids.length]
  const work = own ? { ...own, fanArt: false, codePath: own.source } : works[key]
  const widths = key === 'tides' ? [800,1600,2304] : [800,1600]
  cover.dataset.name = own ? own.key : key
  cover.srcset = own ? own.srcset : widths.map(w => `/stills/${key}-${w}.webp ${w}w`).join(', ')
  cover.src = own ? own.cover : `/stills/${key}-1600.webp`
  cover.alt = work.alt
  hero.dataset.open = name.dataset.open = own ? own.key : key
  hero.setAttribute('aria-label', own ? 'Open ' + own.title : 'Explore ' + work.title + ' in 3D')
  name.textContent = work.title
  pick('#inspect-feature').setAttribute('href', own ? play(own.key) : shotURL(key))
  pick('#inspect-feature span').textContent = own ? own.action + ' ' + own.title : 'Inspect ' + work.title
  pick('#feature-code').setAttribute('href', own ? own.source : work.codePath + '#parts')
  pick('#feature-code span').textContent = work.fanArt ? 'Vault code' : 'Read code'
  pick('#hero-fanart').hidden = !work.fanArt
  pick('#type').textContent = work.type
  pick('#counter').textContent = [featured + 1, featuredCount].map(n => String(n).padStart(2,'0')).join(' / ')
}
document.querySelectorAll<HTMLElement>('[data-next]').forEach(b => b.onclick = () => rotate(Number(b.dataset.next)))
let x = 0, y = 0, swiped = false
hero.onpointerdown = e => {
  x = e.clientX
  y = e.clientY
  swiped = false
  hero.setPointerCapture(e.pointerId)
}
hero.onpointerup = e => {
  const dx = e.clientX - x
  if (Math.abs(dx) > Math.max(40, 1.5*Math.abs(e.clientY-y))) {
    swiped = true
    rotate(dx < 0 ? 1 : -1)
  }
}
hero.onkeydown = e => {
  if (e.key === 'ArrowRight' || e.key === 'ArrowLeft') rotate(e.key === 'ArrowRight' ? 1 : -1)
}
cover.draggable = false
for (const b of [hero,name]) b.onclick = e => {
  if (b !== hero || !swiped || e.detail === 0) location.href = pages.includes(b.dataset.open!) ? play(b.dataset.open!) : shotURL(b.dataset.open as Key)
  swiped = false
}

const details = (__FIGURE__ ? {
  tides: ['clock-960', 'Inspect the engraved rings and the orbit of the brass sun.'],
  aurelian: ['aurelian-800', 'Orbit the six arches and explore the skyline at the stern.'],
  bane: ['bane-800', 'Turn the figure, examine the mask and try all nine animations.'],
} : {
  tides: ['clock-960', 'Inspect the engraved rings and the orbit of the brass sun.'],
  aurelian: ['aurelian-800', 'Orbit the six arches and explore the skyline at the stern.'],
}) as Record<Key, [string, string]>
const places = (__FIGURE__ ? {
  tides: ['port-960', 'Walk in from the sea and climb the stairs to the solar clock.'],
  aurelian: ['gate-960', 'Leave the dry dock and pilot Aurelian over the planet.'],
  bane: ['pump-960', 'Move through the pump chamber. Run, jump and try a combination.'],
} : {
  tides: ['port-960', 'Walk in from the sea and climb the stairs to the solar clock.'],
  aurelian: ['gate-960', 'Leave the dry dock and pilot Aurelian over the planet.'],
}) as Record<Key, [string, string]>
const filters = document.querySelectorAll<HTMLButtonElement>('[data-filter]')
function show(filter = 'all') {
  filters.forEach(b => b.setAttribute('aria-pressed', String(b.dataset.filter === filter)))
  pick('#collection').innerHTML = ids.map(k => {
    const w = works[k]
    const scene = filter === 'scenes', model = filter === 'models'
    const [picture, text] = scene ? places[k] : model ? details[k] : [k+'-800', w.caption]
    const url = shotURL(k, scene ? 'play' : 'inspect', model ? w.close : '')
    const action = scene ? w.action : 'Inspect'
    // The flight shows two workshops: the ship and its dock.
    const code = scene && k === 'aurelian' ? [[w.codePath, 'Ship code'], ['/code/berth/', 'Dock code']] : [[w.codePath, w.codeLabel]]
    return `<article class="entry">
      <a href="${url}" aria-label="${action} ${scene ? w.place : w.title}">
        <div class="picture">
          <img src="/stills/${picture}.webp" alt="" width="800" height="564" loading="lazy">
          <span class="chip">${w.type}</span>
        </div>
        <h3>${scene ? w.place : model ? w.subject : w.title} ${icon('up')}</h3>
      </a>
      <p>${text}</p>
      <p class="license-note${w.fanArt ? ' fanart' : ''}">${w.licenseLabel}</p>
      <div class="entry-meta">
        <a class="text-link" href="${url}">${scene ? w.action : 'View in 3D'} ${icon('arrow')}</a>
        ${code.map(([path, label]) => `<a class="text-link" href="${path}">${label} ${icon('up')}</a>`).join('\n        ')}
        <button class="text-link" data-files="${k}" aria-label="Download ${w.title} files">GLB ${icon('down')}</button>
      </div>
    </article>`
  }).join('')
  if (filter !== 'models') pick('#collection').insertAdjacentHTML('beforeend', hosted.map(w => `
    <article class="entry"><a href="${play(w.key)}">
      <div class="picture"><img src="/stills/${w.key}-800.webp" alt="" width="800" height="564" loading="lazy">
      <span class="chip">${w.type}</span></div><h3>${w.title} ${icon('up')}</h3></a>
      <p>${w.caption}</p>
      <p class="license-note">${w.license}</p>
      <div class="entry-meta"><a class="text-link" href="${play(w.key)}">${w.action} ${icon('arrow')}</a>
      <a class="text-link" href="${w.source}">Code ${icon('up')}</a></div></article>`).join(''))
}
filters.forEach(b => b.onclick = () => show(b.dataset.filter))
show()

const setup = pick<HTMLDialogElement>('#install')
// Use the same install instructions and commands as the no-JS page.
const commands = Array.from(document.querySelectorAll('#setup code'), node => node.textContent ?? '')
document.querySelectorAll('#setup code').forEach((node, i) => {
  node.insertAdjacentHTML('afterend', `<button class="text-link" data-command="${i}">Copy command ${icon('copy')}</button>`)
})
document.querySelectorAll<HTMLButtonElement>('[data-install]').forEach(b => b.onclick = () => setup.showModal())
document.querySelectorAll<HTMLDialogElement>('.panel').forEach(d => {
  pick('.dismiss',d).onclick = () => d.close()
  d.onclick = e => {
    if (e.target !== d) return
    const b = d.getBoundingClientRect()
    if (e.clientX < b.left || e.clientX > b.right || e.clientY < b.top || e.clientY > b.bottom) d.close()
  }
})
document.addEventListener('click', e => {
  const download = (e.target as Element).closest<HTMLElement>('[data-files]')
  if (download) {
    e.preventDefault()
    downloads(download.dataset.files as Key)
    return
  }
  const target = (e.target as Element).closest<HTMLElement>('[data-command],[data-copy-example]')
  if (!target) return
  const {command, copyExample} = target.dataset
  if (command !== undefined) void copy(commands[Number(command)])
  else if (copyExample) void copy('greenware examples --copy '+copyExample+' --out programs')
})

const flip = pick<HTMLButtonElement>('#switch'), digit = pick('#toggle'), turn = pick('#turntable')
const hullFlip = pick<HTMLButtonElement>('#hull-switch')
let six = false, spinning = false
let demo: Awaited<ReturnType<typeof import('./sample').compareShip>> | undefined
let building = false
function updateExample() {
  const next = six ? 'Use three arches' : 'Use six arches'
  digit.textContent = six ? '6' : '3'
  digit.setAttribute('aria-label', next)
  hullFlip.innerHTML = flip.innerHTML = next + ' ' + icon('switch')
  turn.setAttribute('aria-label', spinning ? 'Pause rotation' : 'Start rotation')
  turn.innerHTML = icon(spinning ? 'pause' : 'play')
  const m = six ? works.aurelian.asset : sparse
  pick('#comparison').textContent = `${number(m.triangles)} triangles · ${m.primitives} mesh primitives · ${mb(m.bytes)}. Toggle between two builds from the same Python file.`
  demo?.sync(six, spinning)
}
async function loadSample() {
  if (building || demo) return
  building = true
  pick('#sample-label').textContent = 'Loading Aurelian…'
  try {
    demo = await (await import('./sample')).compareShip(six)
    updateExample()
  } catch (e) {
    console.error(e)
    pick('#sample-label').textContent = '3D unavailable · Select a number to retry'
  } finally {
    building = false
  }
}
turn.onclick = () => { spinning = !spinning; updateExample(); void loadSample() }
function changeHull() {
  six = !six
  updateExample()
  void loadSample()
  const study = pick('#study')
  const r = study.getBoundingClientRect()
  const visible = Math.min(innerHeight, r.bottom) - Math.max(0, r.top)
  if (visible < .8 * Math.min(innerHeight, r.height)) {
    study.scrollIntoView({block: 'center'})
  }
}
hullFlip.onclick = flip.onclick = digit.onclick = changeHull
updateExample()
let onScreen = false
function maybeSample() {
  if (!onScreen || document.hidden || document.querySelector('dialog[open]')) return
  watch.disconnect()
  window.removeEventListener('visibilitychange', maybeSample)
  document.querySelectorAll('dialog').forEach(d => d.removeEventListener('close', maybeSample))
  void loadSample()
}
const watch = new IntersectionObserver(([e]) => { onScreen = e.isIntersecting; maybeSample() })
watch.observe(pick('#sample'))
window.addEventListener('visibilitychange', maybeSample)
document.querySelectorAll('dialog').forEach(d => d.addEventListener('close', maybeSample))

const viewer = pick<HTMLDialogElement>('#viewer')
let stop: (() => void) | undefined
let active = 0
let backTo = location.hash.startsWith('#view/') ? '#gallery' : location.hash
function exitViewer() {
  history.replaceState(null, '', location.pathname + location.search + backTo)
  void route()
}
async function route(playClick?: { event: MouseEvent, cancel: AbortController }) {
  const serial = ++active
  stop?.()
  stop = undefined
  const [view, key, mode, shot = ''] = location.hash.split('/')
  if (view !== '#view' || !ids.includes(key as Key)) {
    if (viewer.open) viewer.close()
    backTo = location.hash
    return
  }
  let shotName = ''
  try { shotName = decodeURIComponent(shot) } catch { /* Fall back to the first view. */ }
  if (!viewer.open) {
    viewer.innerHTML = '<p class="preparing">Preparing viewer…</p>'
    viewer.showModal()
  }
  try {
    const {open} = await import('./viewer')
    if (serial === active) stop = open(viewer, key as Key, mode === 'play', shotName, exitViewer, playClick)
    else playClick?.cancel.abort()
  } catch (err) {
    playClick?.cancel.abort()
    if (serial !== active) return
    console.error(err)
    exitViewer()
    notify('The viewer could not start. Reload the page and try again.')
  }
}
viewer.oncancel = e => { e.preventDefault(); exitViewer() }
// Hand the gesture directly to this navigation only. Bookmarks, history,
// touch and keyboard links keep their normal hash navigation and never lock.
document.addEventListener('click', e => {
  if (!e.isTrusted || e.defaultPrevented || e.button !== 0 || !e.detail ||
      e.ctrlKey || e.altKey || e.metaKey || e.shiftKey || !(e.target instanceof Element)) return
  const type = (e as PointerEvent).pointerType
  if (type ? type !== 'mouse' : !matchMedia('(hover: hover) and (pointer: fine)').matches) return
  const link = e.target.closest<HTMLAnchorElement>('a[href^="#view/"]')
  if (!link || link.target || link.hasAttribute('download') ||
      !ids.some(key => link.hash === shotURL(key, 'play'))) return
  e.preventDefault()
  history.pushState(null, '', link.hash)
  // The viewer and scene both load asynchronously. A new gesture or a tab
  // switch invalidates the original click, even while the viewer is importing.
  const cancel = new AbortController()
  for (const event of ['pointerdown', 'keydown', 'blur', 'pagehide', 'visibilitychange'])
    window.addEventListener(event, () => cancel.abort(), { once: true, signal: cancel.signal })
  void route({ event: e, cancel })
})
window.addEventListener('hashchange', () => { void route() })
window.addEventListener('pagehide', e => { if (!e.persisted) { stop?.(); demo?.dispose() } })
void route()
