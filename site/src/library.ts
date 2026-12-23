import { copyCommand, waitingNote } from './availability'
import inventory from '../../examples/index.json'
import { pick, safe } from './ui'
import { icon } from './icons'
import { BANE_FANART_NOTICE, ids, shotURL, type Key } from './works'

declare const __FIGURE__: boolean

// Only finished programs with a corresponding 3D view get a picture here.
// Keep the downloadable character distinct from its editable environment.
type Exhibit = { key?: Key, picture: string, subject: string, code: string, scene?: boolean }
const exhibits = new Map<string, Exhibit>([
  ['example:gallery/tides', { key: 'tides', picture: 'tides-800', subject: 'The observatory', code: '/code/gallery/' }],
  ['example:aurelian', { key: 'aurelian', picture: 'aurelian-800', subject: 'The ship', code: '/code/aurelian/' }],
  ['example:berth', { key: 'aurelian', picture: 'gate-960', subject: 'Meridian Station', code: '/code/berth/', scene: true }],
  ['example:pumpvault', __FIGURE__
    ? { key: 'bane', picture: 'pump-960', subject: 'The environment for Bane', code: '/code/pumpvault/', scene: true }
    : { picture: 'pump-960', subject: 'The Pump Vault environment', code: '/code/pumpvault/' }],
  ['example:saltline', { picture: 'saltline-800', subject: 'The town and harbour', code: '/code/saltline/' }],
  ['example:dove', { picture: 'dove-800', subject: 'The desert road', code: '/code/dove/' }],
])

const groups = [
  ['showcase', 'Showcase', __FIGURE__
    ? 'Start here for visual references. The programs are Apache-2.0. Gallery of Tides, Aurelian, Meridian Anchorage, The Pump Vault, Dove Wash and Saltline build CC0-1.0 art. Bane is third-party fan art excluded from CC0 and Apache-2.0.'
    : 'Start here for visual references. The programs are Apache-2.0. Gallery of Tides, Aurelian, Meridian Anchorage, The Pump Vault, Dove Wash and Saltline build CC0-1.0 art.'],
  ['technique', 'Techniques', 'Focused examples for learning a particular operation, from joint weights to steering.'],
  ['component', 'Scene parts', 'Individual pieces of a larger scene. Copy the workshop to see how the piece fits.'],
  ['all', 'All', 'Search the entire library, including scene parts.'],
] as const

export function library() {
  const modal = pick<HTMLDialogElement>('#library')
  const query = pick<HTMLInputElement>('input', modal)
  const index = inventory.examples
  const choices = pick('#categories', modal)
  let active: number | undefined
  choices.innerHTML = groups.map(g => `<button>${g[1]}</button>`).join('')
  const buttons = choices.querySelectorAll('button')
  function render() {
    const text = query.value.trim().toLowerCase()
    // A fresh search reaches all programs. The tabs can then narrow its results.
    // Match words rather than fragments ("lion" should not return "pavilion").
    // Rank direct matches ahead of mentions in a larger scene.
    const words = (value: string) => new Set((value.toLowerCase().match(/[a-z0-9]+/g) ?? [])
      .map(w => w.length > 3 ? w.replace(/(?<!s)s$/, '') : w))
    const terms = [...words(text)]
    const matches = index.flatMap(row => {
      const names = words([row.id, row.title, row.entry].join(' '))
      const tags = words(row.tags.join(' '))
      const notes = words([row.description, row.edit, exhibits.get(row.id)?.subject].join(' '))
      if (text && (!terms.length || !terms.every(w => names.has(w) || tags.has(w) || notes.has(w)))) return []
      const exact = [row.id, row.entry, row.title.toLowerCase()].includes(text)
      const score = terms.reduce((n, w) => n + (names.has(w) ? 4 : 0) + (tags.has(w) ? 2 : 0), exact ? 100 : 0)
      return [{ row, score }]
    }).sort((a, b) => b.score - a.score).map(hit => hit.row)
    const i = active ?? (text.length > 0 ? 3 : 0)
    const [tag, , hint] = groups[i]
    buttons.forEach((b, k) => b.setAttribute('aria-pressed', String(i === k)))
    const rows = tag === 'all' ? matches : matches.filter(row => row.tags.includes(tag))
    pick('#purpose', modal).textContent = hint
    pick('#hits', modal).textContent = `${rows.length} of ${index.length} programs`
    pick('#entries', modal).innerHTML = rows.map(row => {
      const cmd = copyCommand(row.id)
      const label = groups.find(g => row.tags.includes(g[0]))![1]
      const exhibit = exhibits.get(row.id)
      const exhibitKey = exhibit?.key
      const canOpen = Boolean(exhibitKey && ids.includes(exhibitKey))
      const cover = exhibit ? `<img src="/stills/${exhibit.picture}.webp" width="64" height="42" alt="">` : ''
      const fanArtNote = __FIGURE__ && row.id === 'example:pumpvault'
        ? `<p class="fine"><strong>Character notice:</strong> ${safe(BANE_FANART_NOTICE)}</p>` : ''
      const preview = exhibit ? `
        <a class="text-link" href="${exhibit.code}">Code walkthrough ${icon('arrow')}</a>
        ${canOpen && exhibitKey ? `<a class="text-link" data-exhibit href="${shotURL(exhibitKey, exhibit.scene ? 'play' : 'inspect')}">
          ${exhibit.scene ? 'Enter scene' : 'Inspect in 3D'} ${icon('up')}
        </a>
        <button class="text-link" data-files="${exhibitKey}">GLB files ${icon('down')}</button>` : ''}` : ''
      return `<details data-example="${safe(row.id)}"><summary>${cover}<b>${safe(row.title)}</b><span class="mono">${label}</span></summary>
        <p>${safe(row.description)}</p>
        ${row.note ? `<p class="fine">${safe(row.note)}</p>` : ''}
        ${fanArtNote}
        <p class="fine">${safe(row.edit)}</p>
        ${cmd ? `<code>${safe(cmd)}</code>` : `<p class="fine">${waitingNote}</p>`}
        <div class="actions">
          ${cmd ? `<button class="text-link" data-copy-example="${safe(row.id)}">Copy command ${icon('copy')}</button>`
            : `<a class="text-link" href="https://github.com/instruktlabs/greenware/blob/main/examples/${safe(row.entry)}" target="_blank" rel="noopener noreferrer">Python on GitHub ${icon('up')}</a>`}
          ${preview}
        </div></details>`
    }).join('') || '<p>No match. Choose All, or try “walk”, “wood” or “scene”.</p>'
  }
  buttons.forEach((b, i) => b.onclick = () => { active = i; render() })
  pick('#entries', modal).onclick = event => {
    if ((event.target as Element).closest('[data-exhibit]') && !event.metaKey && !event.ctrlKey && !event.shiftKey)
      modal.close()
  }
  query.oninput = () => { active = undefined; render() }
  render()
  modal.showModal()
  query.focus()
}
