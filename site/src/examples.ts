import './base.css'
import './examples.css'
import catalog from '../../examples/index.json'
import { pick, safe } from './ui'
import type { ModelView } from './example-model'
import { pages, play, polished } from './collections'
import { copyCommand } from './availability'

type Entry = typeof catalog.examples[number]
declare const __FIGURE__: boolean, __STUDIES__: boolean, __WORKSHOPS_URL__: string
type Media = Record<string,{model:string|string[], poster:string, part:string}>
let rows = [...catalog.examples]
const gallery = document.body.dataset.page === 'gallery', place = gallery ? 'Gallery' : 'Examples'
// Earlier links to workshop entries that are now in the example library.
const moved:Record<string,string>={}
const studies:Record<string,string>={}
const showcases:Record<string,string>={'example:gallery/tides':'tides','example:berth':'aurelian','example:saltline':'saltline','example:dove':'dove'}
if (__FIGURE__) showcases['example:pumpvault']='bane'
const featured=['example:gallery/tides','example:berth',...(__FIGURE__?['example:pumpvault']:[]),'example:saltline','example:dove',
  'example:aurelian','example:bane','example:saltline/redline','example:saltline/afterglow','example:dove/joshua','example:gallery/armillary','example:dove/kestrel','example:gallery/griffin','example:dove/culvert','example:gallery/lion','example:dove/scrub','local:slipway/dinghy','example:surveyor','example:pipit']
const rank=(r:Entry)=>featured.includes(r.id)?featured.indexOf(r.id):featured.length
const subject:Record<string,string>={tides:'Solar clock',...(__FIGURE__?{bane:'Bane · Fan art'}:{}),aurelian:'Aurelian',saltline:'Explore and spar',dove:'Ride or walk'}
let sources:Promise<Record<string,string>>|undefined
const input = pick<HTMLInputElement>('input')
const filter = pick<HTMLSelectElement>('nav select')
const cards = pick('#cards')
const file = pick<HTMLSelectElement>('#file')
const title = (s:string) => s.replaceAll('_',' ').replace(/\b[a-z]/g,c=>c.toUpperCase())
const workshop = (row:Entry) => row.entry.split('/')[0]
/** The gallery names a workshop for its scene. */
const named:Record<string,string>={gallery:'Gallery of Tides',berth:'Meridian Anchorage',pumpvault:'The Pump Vault',dove:'Dove Wash'}
const href = (r:Entry) => '#item/'+encodeURIComponent(r.id)
let media:Media, current:Entry | undefined, view:ModelView | undefined
let mode = 'scene', request:AbortController | undefined, readNumber=0

function browse() {
  const query = input.value.toLowerCase().trim().split(/\s+/)
  const results = rows.filter(r=>r.tags.includes(mode) && (!filter.value || workshop(r)===filter.value) &&
    query.every(q=>[r.title, subject[showcases[r.id]]||"", r.entry, ...r.tags,r.description].join(' ').toLowerCase().includes(q)))
  for (const button of document.querySelectorAll<HTMLButtonElement>('[data-mode]')) {
    button.setAttribute('aria-pressed',String(button.dataset.mode===mode))
    pick('span',button).textContent=String(rows.filter(r=>r.tags.includes(button.dataset.mode!)).length)
  }
  pick('#status').textContent=results.length ? results.length+' '+(results.length===1?'result':'results') : 'No matches. Try another workshop or search.'
  cards.classList.toggle('assets',mode==='asset')
  cards.innerHTML=results.map(r=>{
    const key=showcases[r.id]
    const poster=key && !pages.includes(key)?'/stills/'+key+'-800.webp':media[r.id].poster
    return `<article><a href="${key?play(key):href(r)}">
      <img src="${safe(poster)}" loading="lazy" alt="">
      <span>${key?subject[key]:r.tags.includes('fan-art')?'Fan art · Not CC0':safe(title(workshop(r)))}</span><strong>${safe(r.title)}</strong></a>
      ${key?`<div><a href="${play(key)}">Open scene ↗</a><a href="${href(r)}">Inspect setting &amp; code</a></div>`:''}</article>`
  }).join('')
}

async function source() {
  const n=++readNumber, path=file.value
  pick('#github').hidden=path in studies&&!(path.split('/')[0] in catalog.workshops)
  pick<HTMLAnchorElement>('#github').href='https://github.com/instruktlabs/greenware/blob/main/examples/'+path
  const code=pick('code')
  code.textContent='Loading…'
  try {
    sources??=fetch('/library/sources.json').then(r=>r.json())
    const body=studies[path]??(await sources)[path]
    // Long mesh data is listed but not copied into the page.
    if (n===readNumber) code.textContent=body??'This file holds mesh data rather than code to read. Open it on GitHub'+(current&&copyCommand(current.id)?', or copy the workshop with\n'+copyCommand(current.id):'.')
  } catch {if(n===readNumber) code.textContent='Could not load this file. Try the repository link.'}
}

async function route() {
  request?.abort()
  view?.dispose()
  view=undefined
  const old=Object.keys(moved).find(id=>'#item/'+encodeURIComponent(id)===location.hash)
  if(old) history.replaceState(null,'','#item/'+encodeURIComponent(moved[old]))
  const row=rows.find(r=>href(r)===location.hash)
  pick('#detail').hidden=!row
  pick('#browse').hidden=!!row
  if (!row) {
    mode=location.hash==='#assets'?'asset':'scene'
    document.title=place+' · Greenware'
    browse()
    if (current) document.querySelector<HTMLAnchorElement>('a[href="'+href(current)+'"]')?.focus()
    current=undefined
    return
  }
  current=row
  request=new AbortController()
  const signal=request.signal
  window.scrollTo({top:0,behavior:'instant'})
  document.title=row.title+' · Greenware'
  pick('#title').textContent=row.title
  // Fan art carries its notice wherever it is offered.
  pick('#description').textContent=row.description+(row.tags.includes('fan-art')?' '+row.note:'')
  pick('#edit').textContent=row.edit
  pick<HTMLAnchorElement>('#back').href=mode==='asset'?'#assets':'#scenes'
  pick('#related').innerHTML=rows.filter(r=>r!==row&&workshop(r)===workshop(row))
    .map(r=>`<a href="${href(r)}">${safe(r.title)}</a>`).join('')||'Single asset'
  const full=pick<HTMLAnchorElement>('#complete'), key=showcases[row.id]
  full.hidden=!key
  if(key){
    full.href=play(key)
    full.textContent='Open full scene · '+subject[key]+' ↗'
    pick('#description').append(' This inspector counts the workshop setting alone.')
  }
  const folder=workshop(row)
  file.replaceChildren(...[row.entry,...Object.values(catalog.workshops[folder as keyof typeof catalog.workshops]??Object.keys(studies).filter(p=>p.startsWith(folder+'/')).map(p=>p.slice(folder.length+1)))
    .filter(s=>(s.endsWith('.py')||s.endsWith('.json')&&folder+'/'+s in studies)).map(s=>folder+'/'+s).filter(s=>s!==row.entry)].map(f=>new Option(f,f)))
  void source()
  if(new URLSearchParams(location.search).has('code')) pick('#source').scrollIntoView()
  for (const k of ['draws','triangles','count']) pick('#'+k).textContent='—'
  pick('#mode').textContent=''
  offer(row)
  motion.hidden=true
  motion.setAttribute('aria-pressed','false')
  pick('#materials').replaceChildren()
  pick('#wire').setAttribute('aria-pressed','false')
  pick('#loading').textContent='Loading model…'
  try {
    const {openModel}=await import('./example-model')
    signal.throwIfAborted()
    const instance=await openModel(media[row.id],row.entry,signal)
    if (signal.aborted) {instance.dispose();return}
    view=instance
    motion.hidden=!view.moves
    motion.textContent=view.moves
    pick('#loading').textContent=''
  } catch (err) {
    if (!signal.aborted) {
      console.error(err)
      pick('#loading').textContent='Could not open this 3D model. The source remains available below.'
    }
  }
}
pick('#jump').onclick=e=>{e.preventDefault();pick('#source').scrollIntoView();file.focus({preventScroll:true})}
pick('#wire').onclick=()=>view?.toggle()
const motion=pick<HTMLButtonElement>('#play')
motion.onclick=()=>{
  const on=motion.getAttribute('aria-pressed')!=='true'
  motion.setAttribute('aria-pressed',String(on))
  view?.play(on)
}
/** Link the file on show. Workshops that only the site has carry their own terms and get no link. Neither does a model stored in several files, such as Dove Wash. */
function offer(row:Entry) {
  const {model,part}=media[row.id], link=pick<HTMLAnchorElement>('#glb')
  pick('#get').hidden=!catalog.examples.some(r=>r.id===row.id)||!!part||Array.isArray(model)
  link.download=row.id.replace('example:','').replaceAll('/','-')+'.glb'
  if(typeof model==='string') link.href=model
}
pick('#reset').onclick=()=>view?.reset()
pick('#fit').onclick=()=>view?.fit()
file.onchange=source
input.oninput=browse
filter.onchange=browse
for (const button of document.querySelectorAll<HTMLButtonElement>('[data-mode]'))
  button.onclick=()=>{ location.hash=button.dataset.mode==='asset'?'assets':'scenes' }
async function start(){
  const response=await fetch('/library/index.json')
  if(!response.ok) throw Error('Missing staged library')
  media=await response.json()
  if(__STUDIES__){
    const extra=await (await fetch(__WORKSHOPS_URL__)).json()
    Object.assign(studies,extra.files)
    Object.assign(media,extra.media)
    for(const entry of extra.entries){
      const twin=rows.find(r=>r.entry===entry.entry)
      if(!twin){rows.push(entry);continue}
      moved[entry.id]=twin.id
      media[twin.id]=extra.media[entry.id]
    }
  }
  // Dove Wash models arrive with the reviewed workshops. Leave its rows out of a build without them.
  rows=rows.filter(r=>media[r.id]||workshop(r)!=='dove').filter(r=>!gallery||polished.includes(workshop(r))).sort((a,b)=>rank(a)-rank(b))
  for(const folder of [...new Set(rows.map(workshop))].sort()) filter.add(new Option(gallery&&named[folder]||title(folder),folder))
  if (!rows.every(row=>media[row.id]?.poster && media[row.id]?.model)) throw Error('Incomplete library')
  addEventListener('hashchange',route)
  await route()
}
start().catch(e=>{console.error(e);pick('#status').textContent='Example media unavailable. Please reload the page.'})
