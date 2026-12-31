// Where three.js, which shares no code with Greenware, puts every triangle corner of a GLB before any clip plays.
//   node still_corners.mjs <file>
import { readFile } from "node:fs/promises";
import { Matrix3, Vector3 } from "three";
import { GLTFLoader } from "three/addons/loaders/GLTFLoader.js";

globalThis.self = globalThis;
const data = new Uint8Array(await readFile(process.argv[2]));
const { scene } = await new GLTFLoader().parseAsync(data.buffer, "");
scene.updateMatrixWorld(true);
const out = [], at = new Vector3();
scene.traverse(o => {
  if (!o.isMesh) return;
  const { attributes: { position, normal }, index } = o.geometry;
  const corners = index ? [...index.array] : [...Array(position.count).keys()];
  const turn = new Matrix3().getNormalMatrix(o.matrixWorld);
  out.push({
    points: corners.map(i => o.getVertexPosition(i, at).applyMatrix4(o.matrixWorld).toArray()),
    normals: normal && !o.isSkinnedMesh
      ? corners.map(i => at.fromBufferAttribute(normal, i).applyMatrix3(turn).normalize().toArray()) : null,
    mirrored: o.matrixWorld.determinant() < 0,
  });
});
console.log(JSON.stringify(out));
