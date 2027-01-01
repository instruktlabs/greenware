// The background crowd, live. The drawing code is the repository's own, in tools/crowd.
import './crowd.css'
import * as THREE from 'three/webgpu'
import { OrbitControls } from 'three/addons/controls/OrbitControls.js'
import { Crowd } from '../../tools/crowd/crowd.js'
import { readCrowd } from '../../tools/crowd/choose.js'
import { FOCUS, VIEWS, look, measure, scenery, sheet, travel } from '../../tools/crowd/stand.js'
import { kind as faceKind, columns as faceColumns, rows as faceRows } from '../../tools/crowd/pictures/faces.json'
import { kind as clothKind, columns as clothColumns, rows as clothRows } from '../../tools/crowd/pictures/garments.json'
import faceUrl from '../../tools/crowd/pictures/faces.webp?url'
import clothUrl from '../../tools/crowd/pictures/garments.webp?url'
import { people as model, places } from './data/crowd.json'
import { readBytes } from './transfer.ts'

const $ = id => document.getElementById(id)
const canvas = document.querySelector('canvas')
const ask = new URLSearchParams(location.search)
const small = matchMedia('(pointer: coarse)').matches || innerWidth < 760
const calm = matchMedia('(prefers-reduced-motion: reduce)').matches
const say = text => { $('status').textContent = text; $('status').hidden = !text }

async function start() {
  const renderer = new THREE.WebGPURenderer({ canvas, antialias: true, powerPreference: 'high-performance', forceWebGL: ask.has('webgl') })
  const [, bytes, placed, faces, garments] = await Promise.all([
    renderer.init(),
    readBytes(model, new AbortController().signal),
    fetch('/models/' + places.file).then(r => { if (!r.ok) throw Error('Missing places'); return r.json() }),
    sheet({ kind: faceKind, columns: faceColumns, rows: faceRows }, faceUrl),
    sheet({ kind: clothKind, columns: clothColumns, rows: clothRows }, clothUrl),
  ])
  renderer.toneMapping = THREE.NeutralToneMapping
  const scene = new THREE.Scene(), camera = new THREE.PerspectiveCamera(45, 1, .1, 200)
  scenery(scene)
  const file = readCrowd(bytes), everyone = placed.people, sheets = { faces, garments }
  const controls = new OrbitControls(camera, canvas)
  controls.maxPolarAngle = Math.PI / 2 - .02
  controls.maxDistance = 60

  let crowd, now = 0, touring = false, began = 0, lastCheer = 0
  const count = () => { // the list is in no order, so its first part is a mixed crowd too
    crowd.limit(Number($('people').value))
    $('many').textContent = crowd.count.toLocaleString('en')
  }
  const fill = () => {
    if (crowd) { scene.remove(crowd.group); crowd.dispose() }
    crowd = new Crowd(file, everyone, $('pictures').checked ? sheets : {})
    scene.add(crowd.group)
    count()
  }
  const cheer = () => { crowd.cheer(now, FOCUS); lastCheer = now }
  const tour = on => { touring = on; began = now; $('tour').setAttribute('aria-pressed', String(on)) }
  const visit = view => { tour(false); controls.target.set(...look(camera, VIEWS[view])); controls.update() }
  const fit = () => {
    renderer.setPixelRatio(Math.min(devicePixelRatio, small ? 2 : 1.5))
    renderer.setSize(innerWidth, innerHeight, false)
    camera.aspect = innerWidth / innerHeight
    camera.updateProjectionMatrix()
  }

  Object.assign($('people'), { max: everyone.length, value: small ? 600 : everyone.length })
  $('people').oninput = count
  $('pictures').onchange = fill
  $('cheer').onclick = cheer
  $('near').onclick = () => visit('close')
  $('far').onclick = () => visit('far')
  $('tour').onclick = () => touring ? visit('far') : tour(true)
  controls.addEventListener('start', () => { // take over from where the tour is
    if (!touring) return
    tour(false)
    controls.target.copy(camera.getWorldDirection(new THREE.Vector3()).multiplyScalar(12).add(camera.position))
  })
  addEventListener('resize', fit)
  fill()
  fit()
  visit('far')
  if (!calm) tour(true)

  let since = performance.now(), frames = 0
  const draw = ms => {
    now = ms / 1000
    if (touring) {
      travel(camera, ((now - began) / 32) % 1)
      if (now - lastCheer > 9) cheer()
    } else controls.update()
    crowd.update(camera, renderer.domElement.height, now)
    renderer.render(scene, camera)
    frames++
    if (ms - since < 500) return
    $('pace').textContent = String(Math.round(frames * 1000 / (ms - since)))
    since = ms
    frames = 0
    const { people, draws, triangles } = crowd.seen
    $('view').textContent = people.toLocaleString('en')
    $('draws').textContent = String(draws)
    $('triangles').textContent = triangles.toLocaleString('en')
  }

  const inputs = [...document.querySelectorAll('.panel button,.panel input')]
  if (!renderer.backend.device) {
    $('measure').disabled = true
    $('progress').textContent = 'The test needs WebGPU, which this browser does not offer here. The crowd itself is drawn with WebGL.'
  }
  $('measure').onclick = async () => {
    renderer.setAnimationLoop(null)
    inputs.forEach(i => { i.disabled = true })
    scene.remove(crowd.group)
    removeEventListener('resize', fit)
    try {
      const told = share => { $('progress').textContent = `Testing… ${Math.round(share * 100)}%` }
      const { rows, gpu } = await measure({ renderer, scene, camera }, file, everyone, sheets, told)
      const time = (people, way) => rows.find(r => r.people === people && r.camera === way).frame_ms.toFixed(1) + ' ms'
      const body = $('report').tBodies[0]
      body.replaceChildren()
      for (const people of new Set(rows.map(r => r.people))) {
        const row = body.insertRow()
        for (const text of [people ? people.toLocaleString('en') : 'Empty stand', time(people, 'still'), time(people, 'moving')]) row.insertCell().textContent = text
      }
      $('report').caption.textContent = `Time for one frame${gpu ? ' on ' + gpu : ''}. A game at 60 frames a second has 16.7 ms.`
      $('report').hidden = false
      $('progress').textContent = ''
    } catch (error) {
      console.error(error)
      $('progress').textContent = 'The test stopped. ' + error.message
    }
    inputs.forEach(i => { i.disabled = false })
    scene.add(crowd.group)
    addEventListener('resize', fit)
    fit()
    visit('far')
    frames = 0
    since = performance.now()
    renderer.setAnimationLoop(draw)
  }

  renderer.setAnimationLoop(draw)
  $('ready').hidden = false
  say('')
  document.body.dataset.ready = renderer.backend.device ? 'webgpu' : 'webgl'
  window.crowdPage = { renderer, camera, controls, visit, seen: () => crowd.seen }
}

start().catch(error => {
  console.error(error)
  say('The crowd did not load. Reload the page, or try a current version of Chrome, Edge, Firefox or Safari.')
  document.body.dataset.ready = 'failed'
})
