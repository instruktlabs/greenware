/**
 * Shows a packed crowd, and measures it. Serve the repository's folder and open /tools/crowd/.
 *
 * ?from=/out/crowd/   where people.glb and crowd.json are. crowd.json says where its picture sheets are
 * ?people=600         draw this many of the people in crowd.json
 * ?plain              leave the picture sheets out
 * ?view=close|far|side, ?time=2.5   a fixed view and moment, for a picture that comes out the same again
 * ?tour               move the camera along the stand and back
 * ?measure            measure at once
 */
import * as THREE from 'three/webgpu';
import { OrbitControls } from 'three/addons/controls/OrbitControls.js';
import { Crowd } from './crowd.js';
import { readCrowd } from './choose.js';
import { FOCUS, VIEWS, look, measure, scenery, sheet, travel } from './stand.js';

const ask = new URLSearchParams(location.search);
const from = ask.get('from') ?? '/out/crowd/';
const $ = (id) => document.getElementById(id);
const measuring = ask.has('measure');
const renderer = new THREE.WebGPURenderer({ antialias: true, forceWebGL: ask.has('webgl'), powerPreference: 'high-performance' });
await renderer.init();
renderer.toneMapping = THREE.NeutralToneMapping;
document.body.append(renderer.domElement);

const scene = new THREE.Scene();
const camera = new THREE.PerspectiveCamera(45, 1, .1, 200);

/** The sheets that crowd.json was placed with. An older file does not name them: then they lie beside it, if anywhere. */
async function pictures(placed) {
  const named = placed.pictures, found = { faces: null, garments: null };
  if (ask.has('plain')) return found;
  await Promise.all(Object.entries(named ?? { faces: 'faces.json', garments: 'garments.json' }).map(async ([kind, path]) => {
    const at = new URL(path, new URL(from, location.href)), answer = await fetch(at);
    if (answer.ok) {
      const record = await answer.json();
      found[kind] = await sheet(record, new URL(record.picture, at).href);
    } else if (named) throw new Error(`${at.pathname} is missing. crowd.json was placed with it, so serve it too or run place.py again.`);
  }));
  return found;
}

async function load(name, how) {
  const answer = await fetch(from + name);
  if (!answer.ok) throw new Error(`${from}${name} is missing. The README of examples/bystanders says how to make it.`);
  return answer[how]();
}

function table(report) {
  const names = Object.keys(report.rows[0]);
  const cells = [names, ...report.rows.map((r) => names.map((n) => String(r[n])))];
  const wide = names.map((_, k) => Math.max(...cells.map((c) => c[k].length)));
  return cells.map((c) => c.map((v, k) => v.padStart(wide[k])).join('  ')).join('\n');
}

try {
  scenery(scene);
  const [bytes, placed] = await Promise.all([load('people.glb', 'arrayBuffer'), load('crowd.json', 'json')]);
  const file = readCrowd(bytes), sheets = await pictures(placed);
  const people = placed.people.slice(0, Number(ask.get('people') ?? placed.people.length));

  const run = async () => {
    renderer.setAnimationLoop(null);
    $('seen').textContent = 'Measuring. This takes under a minute…';
    const report = { ...await measure({ renderer, scene, camera }, file, people, sheets), bytes: bytes.byteLength };
    $('seen').textContent = `${report.gpu}, ${report.size}`;
    $('report').textContent = `${table(report)}\n\n${JSON.stringify(report)}`;
    window.measured = report;
    document.title = 'Measured';
  };
  if (measuring) await run();
  else {
    let crowd = null, now = 0;
    const pictured = Boolean(sheets.faces || sheets.garments);
    /** Draw the first `many` people. They are in no order, so a part of the list is also a mixed crowd. */
    const fill = (many, pictures) => {
      if (crowd) { scene.remove(crowd.group); crowd.dispose(); }
      crowd = new Crowd(file, people.slice(0, many), pictures ? sheets : {});
      scene.add(crowd.group);
      $('many').textContent = many.toLocaleString();
      window.crowd = crowd;
    };
    Object.assign($('people'), { max: people.length, value: people.length });
    Object.assign($('pictures'), { checked: pictured, disabled: !pictured });
    const refill = () => fill(Number($('people').value), $('pictures').checked);
    $('people').oninput = $('pictures').onchange = refill;
    $('choose').hidden = false;
    refill();
    const controls = new OrbitControls(camera, renderer.domElement);
    const go = (view) => { controls.target.set(...look(camera, VIEWS[view])); controls.update(); };
    const fit = () => {
      renderer.setPixelRatio(Math.min(devicePixelRatio, 2));
      renderer.setSize(innerWidth, innerHeight);
      camera.aspect = innerWidth / innerHeight;
      camera.updateProjectionMatrix();
    };
    addEventListener('resize', fit);
    fit();
    go(VIEWS[ask.get('view')] ? ask.get('view') : 'far');
    let touring = ask.has('tour');
    const cheer = () => crowd.cheer(now, FOCUS);
    $('cheer').onclick = cheer;
    const visit = (view) => { touring = false; go(view); };
    $('near').onclick = () => visit('close');
    $('far').onclick = () => visit('far');
    $('tour').onclick = () => { touring = !touring; if (!touring) go('far'); };
    $('measure').onclick = () => run().catch(fail);
    const still = ask.has('time');
    if (still) crowd.cheer(0, FOCUS);
    let since = performance.now(), frames = 0, busy = 0;
    renderer.setAnimationLoop((ms) => {
      const start = performance.now();
      now = still ? Number(ask.get('time')) : ms / 1000;
      if (touring) travel(camera, (now / 24) % 1);
      else controls.update();
      crowd.update(camera, renderer.domElement.height, now);
      renderer.render(scene, camera);
      busy += performance.now() - start;
      frames++;
      if (ms - since > 500) {
        $('pace').textContent = `${Math.round(frames * 1000 / (ms - since))} frames a second, `
          + `${(busy / frames).toFixed(1)} ms of script in each`;
        [since, frames, busy] = [ms, 0, 0];
      }
      const s = crowd.seen;
      $('seen').textContent = `${s.people.toLocaleString()} of ${crowd.look.length.toLocaleString()} people in view, `
        + `${s.draws} draws, ${s.triangles.toLocaleString()} triangles`;
      document.body.dataset.ready = 'yes';
    });
    window.view = { camera, controls, renderer, scene, go };
  }
} catch (error) { fail(error); }

function fail(error) {
  document.title = 'Failed';
  $('seen').textContent = error.message;
  console.error(error);
}
