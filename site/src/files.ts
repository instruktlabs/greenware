declare const __RELEASED__: boolean
import { BANE_FANART_NOTICE, works, type Model, type Key, number, mb } from './works'
import { icon } from './icons'
import sparse from './data/sparse.model.json'

declare const __FIGURE__: boolean

const github = 'https://github.com/instruktlabs/greenware/tree/main/examples/'
const workshop = (path: string, label: string) =>
  `<a class="text-link" href="${github + path}" target="_blank" rel="noopener noreferrer">${label} ${icon('up')}</a>`

const examples = {
  gallery: { id: 'example:gallery/tides', code: '/code/gallery/' },
  pumpvault: { id: 'example:pumpvault', code: '/code/pumpvault/' },
  aurelian: { id: 'example:aurelian', code: '/code/aurelian/' },
  berth: { id: 'example:berth', code: '/code/berth/' },
}

function item(label: string, file: Model, download: string, source?: keyof typeof examples) {
  const clips = file.joints ? ` · ${file.joints} joints · ${file.clips.length} clips` : ''
  const badge = source
    ? '<span class="license-tag">CC0-1.0</span>'
    : (__FIGURE__ ? '<span class="license-tag fanart">Fan art · Not CC0</span>' : '')
  return `<section class="file">
    <h3>${label} ${badge}</h3>
    <div class="file-spec">${number(file.triangles)} triangles · ${number(file.primitives)} draws before batching${clips}</div>
    ${source
      ? '<p class="fine">Original showcase art dedicated under CC0-1.0. Python example code uses Apache-2.0.</p>'
      : (__FIGURE__ ? `<p class="fine">${BANE_FANART_NOTICE}</p>` : '')}
    <div class="actions">
      <a class="button primary" download="${download}.glb" href="/models/${file.file}">${icon('down')} GLB · ${mb(file.bytes)}</a>
      ${source ? `<a class="text-link" href="${examples[source].code}">Code walkthrough ${icon('arrow')}</a>
        ${workshop(source, 'Python on GitHub')}
        <button class="text-link" data-copy-example="${examples[source].id}">Copy command ${icon('copy')}</button>`
      : '<a class="text-link" href="/examples/?code#item/example%3Abane">Python code</a>'}
    </div>
  </section>`
}

export function downloads(key: Key, onClosed?: () => void) {
  const w = works[key]
  const panel = document.createElement('dialog')
  panel.className = 'panel files'
  panel.setAttribute('aria-labelledby', 'files-title')
  const body = key === 'tides'
    ? item('Gallery of Tides', works.tides.asset, 'gallery-of-tides', 'gallery')
    : key === 'aurelian'
      ? item('Aurelian · six arches', works.aurelian.asset, 'aurelian', 'aurelian') +
        item('Aurelian · three arches', sparse, 'aurelian-three', 'aurelian') +
        item('Meridian Anchorage', works.aurelian.environment!, 'meridian-anchorage', 'berth')
      : (__FIGURE__
          ? item('Bane', works.bane.asset, 'bane') + item('The Pump Vault', works.bane.environment!, 'pump-vault', 'pumpvault')
          : '')
  panel.innerHTML = `<button class="circle dismiss" aria-label="Close downloads" autofocus>${icon('close')}</button>
    <div class="overline">${w.title}</div><h2 id="files-title">Download files</h2>
    <p class="fine">The optimized GLBs include geometry and materials. Open them in a viewer with Meshopt and WebP support. Copy a command to get the editable Python from your installation.${__RELEASED__ ? '' : ' Repository links require private preview access until public release.'}</p>
    ${body}
    <p class="fine">${key === 'aurelian' ? 'Both hulls share one program. Set arches to 3 or 6. ' : ''}The viewer supplies the lighting, environment effects and interactive controls.</p>`
  document.body.appendChild(panel)
  panel.querySelector('button')!.onclick = () => panel.close()
  panel.onclick = e => {
    if (e.target !== panel) return
    const b = panel.getBoundingClientRect()
    if (e.clientX < b.left || e.clientX > b.right || e.clientY < b.top || e.clientY > b.bottom) panel.close()
  }
  panel.onclose = () => {
    const notice = panel.querySelector('#notice')
    if (notice) document.body.appendChild(notice)
    panel.remove()
    onClosed?.()
  }
  panel.showModal()
  return panel
}
