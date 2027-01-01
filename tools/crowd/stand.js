/** The place that shows the crowd, and the measurement: shared by page.js here and by the page on greenware.dev. */
import * as THREE from 'three/webgpu';
import { Crowd } from './crowd.js';

export const FOCUS = { x: 0, z: 14 };
export const VIEWS = {
  far: [[17, 9, 27], [0, 1.6, -1]], close: [[1.1, 1.75, 2.5], [.2, 1.15, -.4]], side: [[-10.5, 2.1, 22.5], [-6.5, 1.0, 26.5]],
};
const SIZE = [1920, 1080]; // what is measured, whatever the window's size
const TOGETHER = 10, SETS = 24, WARM = 4; // frames sent before waiting for the graphics card, and how often

/** A stand with stairways, a green to watch, and daylight. */
export function scenery(scene) {
  scene.background = new THREE.Color('#a9bfce');
  scene.add(new THREE.HemisphereLight('#dfeaf5', '#8d8577', 2.1));
  const sun = new THREE.DirectionalLight('#fff1dc', 2.6);
  sun.position.set(14, 22, 26);
  scene.add(sun, sun.target);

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

/** A picture sheet, from the record that pictures.py wrote. `kind` is faces or garments. */
export async function sheet(record, url) {
  const map = await new THREE.TextureLoader().loadAsync(url);
  map.colorSpace = record.kind === 'faces' ? THREE.SRGBColorSpace : THREE.NoColorSpace;
  map.flipY = false;
  map.anisotropy = 4;
  return { map, columns: record.columns, rows: record.rows };
}

const middle = (list) => [...list].sort((a, b) => a - b)[list.length >> 1];
export const look = (camera, [eye, target]) => { camera.position.set(...eye); camera.lookAt(...target); return target; };

/** Drive the camera along the stand and back, so that people come into view, leave it and change level. */
export function travel(camera, share) {
  const turn = share * 2 * Math.PI;
  camera.position.set(Math.sin(turn) * 16, 2.2 + 5 * (1 - Math.cos(turn)) / 2, 7 + 14 * (1 - Math.cos(turn)) / 2);
  camera.lookAt(Math.sin(turn) * 8, 1.6, -3);
}

/**
 * Time the crowd at several sizes, with the camera still and moving. It waits for the graphics card after each set.
 * `tell` hears the finished share, from 0 to 1. Set the renderer's size again afterwards.
 */
export async function measure({ renderer, scene, camera }, file, people, sheets, tell = () => {}) {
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
      tell(rows.length / (counts.length * 2));
      const whole = [], script = [], choosing = [], seen = [];
      let time = 0;
      look(camera, VIEWS.far);
      for (let k = -WARM; k < SETS; k++) {
        const start = performance.now();
        let chose = 0;
        for (let f = 0; f < TOGETHER; f++) {
          time += 1 / 60;
          if (crowd && f === 0 && k % 5 === 0) crowd.cheer(time, FOCUS);
          const before = performance.now();
          if (moving) travel(camera, (k + f / TOGETHER) / SETS);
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
