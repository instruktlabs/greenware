import './base.css'
import './examples.css'
import catalog from '../../examples/index.json'
import { copy, pick, safe } from './ui'
import type { ModelView } from './example-model'
import { play, polished } from './collections'
import { copyCommand, waitingNote } from './availability'

type Entry = typeof catalog.examples[number]
declare const __FIGURE__: boolean, __STUDIES__: boolean, __WORKSHOPS_URL__: string
type Media = Record<string,{model:string|string[], poster:string, part:string}>
let rows = [...catalog.examples]
const gallery = document.body.dataset.page === 'gallery', place = gallery ? 'Gallery' : 'Examples'
// Earlier links to workshop entries that are now in the example library.
const moved:Record<string,string>={}
const studies:Record<string,string>={}
const showcases:Record<string,string>={'example:gallery/tides':'tides','example:berth':'aurelian','example:saltline':'saltline','example:dove':'dove','example:bystanders':'crowd'}
if (__FIGURE__) showcases['example:pumpvault']='bane'
const featured=['example:gallery/tides','example:berth',...(__FIGURE__?['example:pumpvault']:[]),'example:saltline','example:dove',
  'example:aurelian',...(__FIGURE__?['example:bane']:[]),'example:saltline/redline','example:saltline/afterglow','example:dove/joshua','example:gallery/armillary','example:dove/kestrel','example:gallery/griffin','example:dove/culvert','example:gallery/lion','example:dove/scrub','example:bystanders','example:surveyor','example:pipit']
/** The crowd's example is a set of people, so it is an asset. Its page is a scene, so it is listed there too. */
const crowd={title:'Background crowd',description:'1,400 people in a stand, made from twelve figures, with a mix of faces, builds and clothes.'}
const isIn=(r:Entry,kind:string)=>r.tags.includes(kind)||kind==='scene'&&showcases[r.id]==='crowd'
const rank=(r:Entry)=>featured.includes(r.id)?featured.indexOf(r.id):featured.length
const subject:Record<string,string>={tides:'Solar clock',...(__FIGURE__?{bane:'Bane · Fan art'}:{}),aurelian:'Aurelian',saltline:'Explore and spar',dove:'Ride or walk',crowd:'1,400 people, live'}
let sources:Promise<Record<string,string>>|undefined
const input = pick<HTMLInputElement>('input')
const filter = pick<HTMLSelectElement>('nav select')
const cards = pick('#cards')
const file = pick<HTMLSelectElement>('#file')
const title = (s:string) => s.replaceAll('_',' ').replace(/\b[a-z]/g,c=>c.toUpperCase())
const workshop = (row:Entry) => row.entry.split('/')[0]
/** A workshop goes by the name of its scene. */
const named:Record<string,string>={aurora_pass:'Aurora Pass',ridge_lake:'Ridge Lake',solid_edges:'Solid edges',...(__FIGURE__?{bane:'Bane · Fan art'}:{}),gallery:'Gallery of Tides',berth:'Meridian Anchorage',pumpvault:'The Pump Vault',dove:'Dove Wash'}
const href = (r:Entry) => '#item/'+encodeURIComponent(r.id)
let media:Media, current:Entry | undefined, view:ModelView | undefined
let mode = 'scene', request:AbortController | undefined, readNumber=0

function browse() {
  const query = input.value.toLowerCase().split(/[^a-z0-9]+/).filter(Boolean)
  // The library is described in English. Letters it cannot match find nothing, not everything.
  const found = !query.length && input.value.trim() ? [] : rows.filter(r=>(!filter.value || workshop(r)===filter.value) &&
    // Match the start of a word, so "lion" does not bring a pavilion.
    query.every(q=>(' '+[r.title, subject[showcases[r.id]]||"", showcases[r.id]==='crowd'?crowd.title:"", r.entry, ...r.tags,r.description].join(' ').toLowerCase().replace(/[^a-z0-9]+/g,' ')).includes(' '+q)))
  const results = found.filter(r=>isIn(r,mode)), other = mode==='scene'?'asset':'scene', elsewhere = found.length-results.length
  for (const button of document.querySelectorAll<HTMLButtonElement>('[data-mode]')) {
    button.setAttribute('aria-pressed',String(button.dataset.mode===mode))
    pick('span',button).textContent=String(found.filter(r=>isIn(r,button.dataset.mode!)).length)
  }
  const count=(n:number,what:string)=>n+' '+what+(n===1?'':'s')
  // A lion is an asset. Someone looking among the scenes should still find it.
  pick('#status').innerHTML=results.length ? count(results.length,mode)
    : elsewhere ? `No ${mode} matches. <a href="#${other}s">Show ${count(elsewhere,other)}</a>`
    : 'No matches. Try a plainer word, or All workshops.'
  cards.classList.toggle('assets',mode==='asset')
  cards.innerHTML=results.map((r,place)=>{
    const key=showcases[r.id]
    // A scene shows its own picture, with its sky, water and light. The library's pictures are of the bare model.
    const poster=key && key!=='crowd'?'/stills/'+key+'-800.webp':media[r.id].poster
    const {title:name,description}=mode==='scene'&&key==='crowd'?crowd:r
    return `<article><a href="${key?play(key):href(r)}">
      <img src="${safe(poster)}" loading="${place<6?'eager':'lazy'}" alt="">
      <span>${key?subject[key]:r.tags.includes('fan-art')?'Fan art · Not CC0':safe(named[workshop(r)]||title(workshop(r)))}</span><strong>${safe(name)}</strong></a>
      ${mode==='scene'?`<p>${safe(description)}</p>`:''}
      ${key?`<div><a href="${play(key)}">Open scene ↗</a><a href="${href(r)}">${key==='crowd'?'Inspect people':'Inspect setting'} &amp; code</a></div>`:''}</article>`
  }).join('')
}

async function source() {
  const n=++readNumber, path=file.value
  pick('#github').hidden=path in studies&&!(path.split('/')[0] in catalog.workshops)
  pick<HTMLAnchorElement>('#github').href='https://github.com/instruktlabs/greenware/blob/main/examples/'+path
  const code=pick('#source code')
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
    full.textContent=key==='crowd'?'Open the live crowd':'Play the full scene'
    pick('#description').append(key==='crowd'?' The counts below are for the twelve people on their own.':' The counts below are for the setting alone, without its characters or effects.')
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
// The address after # says what is on show, so the skip link must not change it.
pick('.skip').onclick=e=>{e.preventDefault();const main=pick('#content');main.tabIndex=-1;main.focus()}
pick('#jump').onclick=e=>{e.preventDefault();pick('#source').scrollIntoView();file.focus({preventScroll:true})}
pick('#wire').onclick=()=>view?.toggle()
const motion=pick<HTMLButtonElement>('#play')
motion.onclick=()=>{
  const on=motion.getAttribute('aria-pressed')!=='true'
  motion.setAttribute('aria-pressed',String(on))
  view?.play(on)
}
/** Say how to get the example on show: its GLB, or why there is none here, then the command, then the terms. */
function offer(row:Entry) {
  const {model,part}=media[row.id], link=pick<HTMLAnchorElement>('#glb'), split=Array.isArray(model)
  const folder=workshop(row), command=copyCommand(row.id)
  link.hidden=split
  link.textContent=part?'Download the whole scene':'Download GLB'
  link.download=(part?folder:row.id.replace('example:','').replaceAll('/','-'))+'.glb'
  if(typeof model==='string') link.href=model
  pick('#glb-note').textContent=split?'This model comes to the page in several pieces, so there is no single GLB to download. '+(command?'Copy the program below':'Get the program')+' and build it for one.'
    : part?'This piece is part of '+(named[folder]||title(folder))+', which downloads as one file. To get the piece by itself, copy its program and build it.'
    : typeof model==='string'&&model.startsWith('/models/')?'Made small for the web. It opens in viewers that support Meshopt and WebP.':''
  pick('#command').hidden=pick('#copy-label').hidden=!command
  pick('#command code').textContent=command
  pick('#waiting').hidden=!!command
  pick('#waiting').textContent=waitingNote
  const code='<a href="https://github.com/instruktlabs/greenware/blob/main/LICENSING.md" target="_blank" rel="noopener">'
  pick('#terms').innerHTML=row.tags.includes('fan-art')?'No license is claimed or given for this model or its program.'
    // The emblem is Greenware's own logo, which stays a brand mark.
    : folder==='mark'?`The emblem is a Greenware brand mark and is not CC0. The program is ${code}Apache-2.0</a>.`
    : `The model is ${code}CC0-1.0</a>, free to use without credit. The program is Apache-2.0.`
}
pick('#copy').onclick=()=>{if(current) void copy(copyCommand(current.id))}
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
      // Only a private preview of local studies shows entries the example library lacks.
      if(!twin){if(__WORKSHOPS_URL__.endsWith('studies.json'))rows.push(entry);continue}
      moved[entry.id]=twin.id
      media[twin.id]=extra.media[entry.id]
    }
  }
  // Dove Wash models arrive with the reviewed workshops. Leave its rows out of a build without them.
  rows=rows.filter(r=>media[r.id]||workshop(r)!=='dove').filter(r=>!gallery||polished.includes(workshop(r))).sort((a,b)=>rank(a)-rank(b))
  for(const folder of [...new Set(rows.map(workshop))].sort()) filter.add(new Option(named[folder]||title(folder),folder))
  if (!rows.every(row=>media[row.id]?.poster && media[row.id]?.model)) throw Error('Incomplete library')
  addEventListener('hashchange',route)
  await route()
}
start().catch(e=>{console.error(e);pick('#status').textContent='Example media unavailable. Please reload the page.'})
