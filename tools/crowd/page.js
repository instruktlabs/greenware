/**
 * Shows a packed crowd, and measures it. Serve the repository's folder and open /tools/crowd/.
 *
 * ?from=/out/crowd/   where people.glb, crowd.json and any picture sheets are
 * ?people=600         draw this many of the people in crowd.json
 * ?plain              leave the picture sheets out
 * ?view=close|far|side, ?time=2.5   a fixed view and moment, for a picture that comes out the same again
 * ?measure            measure at once
 */
import * as THREE from 'three/webgpu';
import { OrbitControls } from 'three/addons/controls/OrbitControls.js';
import { Crowd } from './crowd.js';
import { readCrowd } from './choose.js';

const ask = new URLSearchParams(location.search);
const from = ask.get('from') ?? '/out/crowd/';
const $ = (id) => document.getElementById(id);
const FOCUS = { x: 0, z: 14 };
const VIEWS = {
  far: [[17, 9, 27], [0, 1.6, -1]], close: [[1.1, 1.75, 2.5], [.2, 1.15, -.4]], side: [[-10.5, 2.1, 22.5], [-6.5, 1.0, 26.5]],
};
const measuring = ask.has('measure');
const SIZE = [1920, 1080]; // what is measured, whatever the window's size
const TOGETHER = 10, SETS = 24, WARM = 4; // frames sent before waiting for the graphics card, and how often

const renderer = new THREE.WebGPURenderer({ antialias: true, forceWebGL: ask.has('webgl'), powerPreference: 'high-performance' });
await renderer.init();
renderer.toneMapping = THREE.NeutralToneMapping;
document.body.append(renderer.domElement);

const scene = new THREE.Scene();
scene.background = new THREE.Color('#a9bfce');
scene.add(new THREE.HemisphereLight('#dfeaf5', '#8d8577', 2.1));
const sun = new THREE.DirectionalLight('#fff1dc', 2.6);
sun.position.set(14, 22, 26);
scene.add(sun, sun.target);
const camera = new THREE.PerspectiveCamera(45, 1, .1, 200);

function scenery() {
  const box = (w, h, d, x, y, z, colour) => {
    const mesh = new THREE.Mesh(new THREE.BoxGeometry(w, h, d), new THREE.MeshLambertMaterial({ color: colour }));
    mesh.position.set(x, y, z);
    scene.add(mesh);
  };
  box(90, .2, 90, 0, -.1, 10, '#8f938c');
  box(16, .02, 10, 0, .011, 14, '#6f8f6a');
  for (let r = 0; r < 16; r++) { // the steps of the stand, and a bench on each. place.py puts seats at these heights
    const y = r * .42, z = -r * .86;
    box(39, y + .001, .86, 0, y / 2, z - .02, r % 2 ? '#a7a39a' : '#b0aca3');
    for (const [w, x] of [[11, 0], [12.4, -13.2], [12.4, 13.2]]) box(w, .06, .38, x, y + .435, z - .04, '#6d5a48');
  }
}

async function sheet(name) {
  if (ask.has('plain')) return null;
  const answer = await fetch(`${from}${name}.json`);
  if (!answer.ok) return null;
  const record = await answer.json();
  const map = await new THREE.TextureLoader().loadAsync(`${from}${record.picture}`);
  map.colorSpace = name === 'faces' ? THREE.SRGBColorSpace : THREE.NoColorSpace;
  map.flipY = false;
  map.anisotropy = 4;
  return { map, columns: record.columns, rows: record.rows };
}

async function load(name, how) {
  const answer = await fetch(from + name);
  if (!answer.ok) throw new Error(`${from}${name} is missing. The README of examples/bystanders says how to make it.`);
  return answer[how]();
}

const middle = (list) => [...list].sort((a, b) => a - b)[list.length >> 1];
const look = ([eye, target]) => { camera.position.set(...eye); camera.lookAt(...target); return target; };

/** Drive the camera along the stand and back, so that people come into view, leave it and change level. */
function travel(share) {
  const turn = share * 2 * Math.PI;
  camera.position.set(Math.sin(turn) * 16, 2.2 + 5 * (1 - Math.cos(turn)) / 2, 7 + 14 * (1 - Math.cos(turn)) / 2);
  camera.lookAt(Math.sin(turn) * 8, 1.6, -3);
}

async function measure(file, people, sheets) {
  const device = renderer.backend.device;
  if (!device) throw new Error('Measuring needs WebGPU, and this browser fell back to WebGL 2.');
  renderer.setPixelRatio(1);
  renderer.setSize(...SIZE, false);
  camera.aspect = SIZE[0] / SIZE[1];
  camera.updateProjectionMatrix();
  const counts = [0, ...[200, 600, 1200].filter((n) => n < people.length), people.length], rows = [];
  for (const n of counts) {
    const crowd = n ? new Crowd(file, people.slice(0, n), sheets) : null;
    if (crowd) scene.add(crowd.group);
    for (const moving of [false, true]) {
      const whole = [], script = [], choosing = [], seen = [];
      let time = 0;
      look(VIEWS.far);
      for (let k = -WARM; k < SETS; k++) {
        const start = performance.now();
        let chose = 0;
        for (let f = 0; f < TOGETHER; f++) {
          time += 1 / 60;
          if (crowd && f === 0 && k % 5 === 0) crowd.cheer(time, FOCUS);
          const before = performance.now();
          if (moving) travel((k + f / TOGETHER) / SETS);
          crowd?.update(camera, SIZE[1], time);
          chose += performance.now() - before;
          renderer.render(scene, camera);
          if (crowd && k >= 0) seen.push(crowd.seen);
        }
        const sent = performance.now();
        await device.queue.onSubmittedWorkDone();
        if (k < 0) continue;
        whole.push((performance.now() - start) / TOGETHER);
        script.push((sent - start) / TOGETHER);
        choosing.push(chose / TOGETHER);
      }
      const of = (key) => Math.round(seen.reduce((sum, s) => sum + s[key], 0) / Math.max(seen.length, 1));
      rows.push({ people: n, camera: moving ? 'moving' : 'still', visible: of('people'), draws: of('draws'),
        triangles: of('triangles'), lists_sent: of('uploads'), choose_ms: +middle(choosing).toFixed(2),
        script_ms: +middle(script).toFixed(2), frame_ms: +middle(whole).toFixed(2),
        slow_frame_ms: +[...whole].sort((x, y) => x - y)[Math.floor(whole.length * .9)].toFixed(2) });
    }
    if (crowd) { scene.remove(crowd.group); crowd.dispose(); }
  }
  const info = device.adapterInfo;
  return { schema: 1, gpu: `${info.vendor} ${info.architecture} ${info.description}`.trim(), size: SIZE.join(' x '), samples: 4,
    pictures: Boolean(sheets.faces || sheets.garments), method: `median of ${SETS} sets of ${TOGETHER} frames, each set timed until the graphics card finished it`, rows };
}

function table(report) {
  const names = Object.keys(report.rows[0]);
  const cells = [names, ...report.rows.map((r) => names.map((n) => String(r[n])))];
  const wide = names.map((_, k) => Math.max(...cells.map((c) => c[k].length)));
  return cells.map((c) => c.map((v, k) => v.padStart(wide[k])).join('  ')).join('\n');
}

try {
  scenery();
  const [bytes, placed, faces, garments] = await Promise.all([load('people.glb', 'arrayBuffer'), load('crowd.json', 'json'),
    sheet('faces'), sheet('garments')]);
  const file = readCrowd(bytes), sheets = { faces, garments };
  const people = placed.people.slice(0, Number(ask.get('people') ?? placed.people.length));

  const run = async () => {
    renderer.setAnimationLoop(null);
    $('seen').textContent = 'Measuring. This takes under a minute…';
    const report = { ...await measure(file, people, sheets), bytes: bytes.byteLength };
    $('seen').textContent = `${report.gpu}, ${report.size}`;
    $('report').textContent = `${table(report)}\n\n${JSON.stringify(report)}`;
    window.measured = report;
    document.title = 'Measured';
  };
  if (measuring) await run();
  else {
    const crowd = new Crowd(file, people, sheets);
    scene.add(crowd.group);
    const controls = new OrbitControls(camera, renderer.domElement);
    const go = (view) => { controls.target.set(...look(VIEWS[view])); controls.update(); };
    const fit = () => {
      renderer.setPixelRatio(Math.min(devicePixelRatio, 2));
      renderer.setSize(innerWidth, innerHeight);
      camera.aspect = innerWidth / innerHeight;
      camera.updateProjectionMatrix();
    };
    addEventListener('resize', fit);
    fit();
    go(VIEWS[ask.get('view')] ? ask.get('view') : 'far');
    let now = 0;
    const cheer = () => crowd.cheer(now, FOCUS);
    $('cheer').onclick = cheer;
    $('near').onclick = () => go('close');
    $('far').onclick = () => go('far');
    $('measure').onclick = () => run().catch(fail);
    const still = ask.has('time');
    if (still) crowd.cheer(0, FOCUS);
    renderer.setAnimationLoop((ms) => {
      now = still ? Number(ask.get('time')) : ms / 1000;
      controls.update();
      crowd.update(camera, renderer.domElement.height, now);
      renderer.render(scene, camera);
      const s = crowd.seen;
      $('seen').textContent = `${s.people.toLocaleString()} of ${people.length.toLocaleString()} people, `
        + `${s.draws} draws, ${s.triangles.toLocaleString()} triangles`;
      document.body.dataset.ready = 'yes';
    });
    window.crowd = crowd;
    window.view = { camera, controls, renderer, scene, go };
  }
} catch (error) { fail(error); }

function fail(error) {
  document.title = 'Failed';
  $('seen').textContent = error.message;
  console.error(error);
}
