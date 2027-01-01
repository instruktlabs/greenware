import assert from "node:assert/strict";
import {readFile} from "node:fs/promises";
import {join} from "node:path";
import {fileURLToPath, pathToFileURL} from "node:url";
import {AnimationClip, AnimationMixer, Bone, Box3, BoxGeometry, Float32BufferAttribute, Frustum, Matrix4, Mesh, MeshBasicMaterial,
  ObjectLoader, PerspectiveCamera, Raycaster, Skeleton, SkinnedMesh, Sphere, Uint16BufferAttribute, Vector3} from "three";
import {clone} from "three/addons/utils/SkeletonUtils.js";
import {followFigures, loadBundle, loadBundleBytes} from "../../importers/greenware-three/index.js";

// Does three.js draw and pick a figure that its bones have carried away? Both ask the mesh's bounding sphere, so this
// needs no graphics card: the same calls the renderer and a click make.
const [figure, yard] = process.argv.slice(2);
globalThis.fetch = async url => new Response(await readFile(fileURLToPath(url)));
const load = () => loadBundleBytes(file => readFile(join(figure, file)), "runner.gw.json");
const figures = root => { const all = []; root.traverse(o => { if (o.isSkinnedMesh) all.push(o); }); return all; };
const v = new Vector3();

// A camera beside the figure, looking at where its skin really is, or with its back to it.
function view(root, away = false) {
  root.updateMatrixWorld(true);
  const box = new Box3().setFromObject(root, true), middle = box.getCenter(new Vector3()), size = box.getSize(new Vector3()).length();
  const camera = new PerspectiveCamera(40, 4 / 3, .01, 1000);
  camera.position.copy(middle).add(new Vector3(2 * size, .2 * size, .1 * size));
  camera.lookAt(away ? camera.position.clone().multiplyScalar(2).sub(middle) : middle);
  camera.updateMatrixWorld(true);
  const frustum = new Frustum().setFromProjectionMatrix(
    new Matrix4().multiplyMatrices(camera.projectionMatrix, camera.matrixWorld.clone().invert()));
  const ray = new Raycaster(camera.position.clone(), middle.clone().sub(camera.position).normalize());
  return {drawn: figures(root).filter(m => !m.frustumCulled || frustum.intersectsObject(m)).length,
    picked: ray.intersectObjects(figures(root), false).length > 0};
}
function seen(root, what) {
  const {drawn, picked} = view(root);
  assert.equal(drawn, figures(root).length, `${what}: a mesh in view is not drawn`);
  assert.ok(picked, `${what}: a click on the figure misses it`);
}
function play(root, name, at) {
  const mixer = new AnimationMixer(root);
  mixer.clipAction(AnimationClip.findByName(root.animations, name)).play();
  mixer.setTime(at);
}
// Every drawn vertex is in the sphere, in the world, where the renderer and a click both use it.
function inside(root, what) {
  root.updateMatrixWorld(true);
  for (const mesh of figures(root)) {
    const {center, radius} = mesh.boundingSphere.clone().applyMatrix4(mesh.matrixWorld);
    for (let i = 0; i < mesh.geometry.attributes.position.count; i++) {
      assert.ok(mesh.getVertexPosition(i, v).applyMatrix4(mesh.matrixWorld).distanceTo(center) <= radius * (1 + 1e-6) + 1e-6, `${what}: vertex ${i} is outside`);
    }
  }
}

const root = await load();
assert.ok(root.isLOD && figures(root).length === 2, "expected one mesh on each of two levels");
seen(root, "at rest");
const copy = clone(root);
copy.animations = root.animations;
seen(copy, "a copy at rest");

// The bundle's own clip, on the figure and on a copy that was made before it played.
play(root, "dash", .999);
seen(root, "after its clip carried it 5 m");
inside(root, "after its clip");
play(copy, "dash", .999);
seen(copy, "a copy, after the clip");
root.position.set(30, 5, -20);
root.scale.setScalar(3);
seen(root, "moved and enlarged by the game");
root.scale.set(1, 2.5, .5);
inside(root, "stretched by the game");

// Culling stays on: what the camera cannot see is not drawn.
assert.ok(figures(root).every(m => m.frustumCulled));
assert.equal(view(root, true).drawn, 0, "a figure behind the camera is still drawn");

// Bones a game poses itself, by any turn, shift and size, halfway between two levels.
let seed = 7;
const random = () => ((seed = seed * 16807 % 2147483647) / 2147483647) * 2 - 1;
const posed = await load();
assert.ok(figures(posed).some(m => m.morphTargetInfluences?.length === 1), "expected a level that blends");
const bones = figures(posed)[0].skeleton.bones, rest = bones.map(b => b.position.clone());
for (let k = 0; k < 40; k++) {
  bones.forEach((bone, i) => {
    bone.quaternion.set(random(), random(), random(), random()).normalize();
    bone.position.copy(rest[i]).add(v.set(random(), random(), random()).multiplyScalar(k % 2 ? .4 : 0));
    bone.scale.setScalar(k % 3 ? 1 : 1 + .4 * random());
  });
  for (const m of figures(posed)) m.morphTargetInfluences?.fill((k % 5) / 4);
  inside(posed, `pose ${k}`);
}

// A placed character moves through its placement root: its bones move and its mesh does not.
const scene = await loadBundle(pathToFileURL(join(yard, "/")).href, "yard.scene.gw.json");
seen(scene, "where the scene placed it");
scene.children.find(o => o.userData.greenwarePlacement).position.set(-3, 0, 10);
seen(scene, "moved through its placement root");

// A sphere the project sets is kept, on a copy too. Null goes back to following the bones.
const [mesh] = figures(root), own = new Sphere(new Vector3(1, 2, 3), 4);
mesh.boundingSphere = own;
assert.equal(mesh.boundingSphere, own);
assert.ok(mesh.clone().boundingSphere.equals(own));
followFigures(root);
assert.equal(mesh.boundingSphere, own, "a second call drops the project's own sphere");
mesh.boundingSphere = null;
assert.ok(!mesh.boundingSphere.equals(own));

// ObjectLoader makes new objects, which followFigures takes up again.
const reopened = followFigures(new ObjectLoader().parse((await load()).toJSON()));
seen(reopened, "reopened at rest");
play(reopened, "dash", .999);
seen(reopened, "reopened, after its clip");

// A face's shapes are stored as offsets.
const geometry = new BoxGeometry(.2, .2, .2), count = geometry.attributes.position.count;
geometry.setAttribute("skinIndex", new Uint16BufferAttribute(new Array(4 * count).fill(0), 4));
geometry.setAttribute("skinWeight", new Float32BufferAttribute(new Array(count).fill([1, 0, 0, 0]).flat(), 4));
geometry.morphAttributes.position = [[.5, 0, 0], [0, .3, 0]].map(d => new Float32BufferAttribute(new Array(count).fill(d).flat(), 3));
geometry.morphTargetsRelative = true;
const face = new SkinnedMesh(geometry, new MeshBasicMaterial()), skull = new Bone();
face.add(skull);
face.bind(new Skeleton([skull]));
followFigures(face);
face.morphTargetInfluences.fill(1);
inside(face, "a face with every shape on");

// Anything without a skin stays as three.js made it.
const plain = new Mesh(new BoxGeometry());
followFigures(plain);
assert.ok(!("boundingSphere" in plain) && !Object.hasOwn(plain, "clone"));
console.log("ok");
