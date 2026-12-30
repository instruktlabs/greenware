// Independent semantic and playback checks for tools/morph_panel.py.
import assert from 'node:assert/strict';
import { readFile } from 'node:fs/promises';
import { validateBytes } from 'gltf-validator';
import { AnimationMixer, Vector3 } from 'three';
import { GLTFLoader } from 'three/addons/loaders/GLTFLoader.js';
import { MeshoptDecoder } from 'meshoptimizer';

const data = new Uint8Array(await readFile(process.argv[2]));
const {issues} = await validateBytes(data);
assert.equal(issues.numErrors + issues.numWarnings, 0, JSON.stringify(issues));
const loader = new GLTFLoader().setMeshoptDecoder(MeshoptDecoder);
const {scene, animations} = await loader.parseAsync(data.buffer, '');
const [panel, base] = scene.getObjectByName('Active').children;
const fixed = scene.getObjectByName('Fixed').children;
assert.equal(fixed.length, 2);
assert.ok(fixed.every(mesh => !mesh.morphTargetInfluences));
assert.deepEqual(panel.morphTargetDictionary, {hinge: 0, lift: 1});
assert.equal(animations.length, 1);
assert.equal(animations[0].name, 'Signal');
const mixer = new AnimationMixer(scene);
mixer.clipAction(animations[0]).play();
const observations = [];
for (const [time, hinge, lift] of [[0,0,0], [.5,.5,0], [1,1,0], [1.5,.5,.5], [2,0,1], [3,0,0]]) {
  mixer.setTime(time);
  assert.deepEqual(panel.morphTargetInfluences, [hinge,lift]);
  const point = panel.getVertexPosition(1, new Vector3());
  const expected = new Vector3(1 + hinge * (Math.sqrt(.75) - 1), .1 * lift, -.5 * hinge);
  assert.ok(point.distanceTo(expected) < 1e-6);
  assert.ok(base.getVertexPosition(1, new Vector3()).distanceTo(new Vector3(1, -.12, 0)) < 1e-6);
  assert.equal(fixed[0].getVertexPosition(1, new Vector3()).z, 0);
  observations.push({time, hinge, lift, position: point.toArray()});
}
console.log(JSON.stringify({issues, observations}, null, 2));
