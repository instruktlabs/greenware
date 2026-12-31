// What three.js, which shares no code with Greenware, makes of a GLB's shape keys: each vertex of a mesh node at some
// moments of a clip. node shape_keys.mjs <file> <node> <clip> <time> <time> ...
import { readFile } from "node:fs/promises";
import { AnimationMixer, LoopOnce, Mesh, Vector3 } from "three";
import { GLTFLoader } from "three/addons/loaders/GLTFLoader.js";
import { MeshoptDecoder } from "three/addons/libs/meshopt_decoder.module.js";

globalThis.self = globalThis;
const [file, name, clip, ...times] = process.argv.slice(2);
const data = new Uint8Array(await readFile(file));
const { scene, animations, parser } = await new GLTFLoader().setMeshoptDecoder(MeshoptDecoder).parseAsync(data.buffer, "");
const index = parser.json.nodes.findIndex(n => n.name === name);  // three.js renames a node named like the scene
const meshes = [];
scene.traverse(o => {
  if (parser.associations.get(o)?.nodes === index) meshes.push(...(o.isMesh ? [o] : o.children.filter(c => c.isMesh)));
});
const mixer = new AnimationMixer(scene);
const action = mixer.clipAction(animations.find(a => a.name === clip));
action.setLoop(LoopOnce).clampWhenFinished = true;
action.play();
const at = new Vector3();
const moments = times.map(time => {
  mixer.setTime(Number(time));
  // Mesh's own method: a skinned mesh would add its pose.
  return meshes.map(m => Array.from({ length: m.geometry.attributes.position.count },
    (_, i) => Mesh.prototype.getVertexPosition.call(m, i, at).toArray()));
});
console.log(JSON.stringify({ names: meshes.map(m => Object.keys(m.morphTargetDictionary ?? {})), moments }));
