// greenware-three: bring a Greenware bundle into three.js on GLTFLoader.
// three.js draws in glTF's own frame (metres, Y up, the asset's front toward +Z), so nothing is turned.
// Every level becomes a child of one object named after the asset: a THREE.LOD when the bundle has far levels,
// each level added at the distance where the level before it hands over (VIEW and the sidecar's pixel rule),
// otherwise a Group.
// A moving part (a slide or a hinge) arrives as its own object, a child of its parent's, its origin at the
// joint, with the joint in userData.greenwareJoint: kind, the axis in the object's own frame, and the limits
// in the bundle's units (metres for a slide, degrees for a hinge, right-handed about the axis).
// A swap slot (M1-51) arrives as its own skinned mesh, named for the slot, beside the asset's root object and bound
// to the same skeleton, with userData.greenwareSwapSlot holding its name and groups: set its `visible` to show or
// hide it.
// An attachment point arrives as an empty object, socket_<name>, a child of the object its part rides in, with
// userData.greenwareAttachment holding its name, role and part. Attachment points are in level 0 only.
// Collision and gameplay data (M0-19): three.js has no physics of its own, so each collision shape arrives as an
// invisible object carrying it, under an object named "collision" beside the levels: named after its group,
// placed and turned in glTF's frame, with userData.greenwareCollision holding the shape (a box's size along the
// object's own axes; a capsule's radius and the length between its sphere centres, along its own Y, as
// CapsuleGeometry lies; a hull's corners in the object's own frame) and the group's surface. The asset's
// userData.greenwareGameplay holds the surface names, the mass and the project's own data.
// A skinned asset (M0-20) arrives as GLTFLoader makes it: SkinnedMeshes under the asset's root node, its bones the
// root node's children, each bone's own +Y along it. The test clip, `test`, is in the asset object's
// `animations`, for an AnimationMixer on that object; the sidecar's `skeleton` gives each bone's role and the clip's
// sample times. Its bounds follow its bones (followFigures), so it stays visible and clickable wherever they go.
// A project's own materials are bound by role (M1-12; see README.md): `roles`, given to loadBundle, names them. Each
// mesh remembers its slot in userData.greenwareSlot: the slot's name, the role name a project maps, and the uuids of
// the GLB's own plain material and of the material Greenware last put there. A mesh drawing any other material is the
// project's own choice, and stays.
import { BufferAttribute, Color, DirectionalLight, DoubleSide, FogExp2, Group, HemisphereLight, LOD, Matrix4, Object3D, Quaternion, Sphere, Vector3 } from "three";
import { GLTFLoader } from "three/addons/loaders/GLTFLoader.js";
import { checkEmbedded, embeddedAsset, setupCompression } from "./embedded.js";

export const IMPORTER = "greenware-three 0.0.0";
// The view the pixel rule is turned into distances for: 1080 lines, a 60 degree vertical field of view.
export const VIEW = { lines: 1080, fov_deg: 60 };

// Nothing is attached here. The game decides which settings to use and where
// to put the light rig, even when it already owns a sky, fog or a sun.
export function sceneEnvironment(placed) {
  const side = placed?.userData?.greenware;
  if (side?.greenware !== "scene-sidecar-1") throw new Error("Pass the loaded Greenware scene root.");
  const world = side.environment;
  if (world === undefined) return null;
  const triple = v => Array.isArray(v) && v.length === 3 && v.every(Number.isFinite);
  const rgb = v => triple(v) && v.every(c => c >= 0 && c <= 1);
  const strength = world?.sun_strength;
  const mist = world?.fog !== undefined || world?.fog_distance !== undefined;
  if (!rgb(world?.sky) || !rgb(world.sun_color) || !triple(world.sun)
      || Math.abs(Math.hypot(...world.sun) - 1) > 1e-6
      || !Number.isFinite(strength) || strength < 0 || !Number.isFinite(Math.fround(strength))
      || (mist && (!rgb(world.fog) || !Number.isFinite(world.fog_distance) || world.fog_distance <= 0
        || !Number.isFinite(Math.fround(1 / world.fog_distance)) || !Number.isFinite(Math.fround(1.69773235 * world.fog_distance))))) {
    throw new Error("Invalid scene environment. Rebuild from the scene program.");
  }
  const [x, y, z] = world.sun;
  const background = new Color(...world.sky);
  const fog = mist ? new FogExp2(new Color(...world.fog), 1 / world.fog_distance) : null;
  const sun = new DirectionalLight(new Color(...world.sun_color), Math.PI * strength);
  sun.position.set(x, z, -y);
  const fill = new HemisphereLight(background.clone(), background.clone().multiplyScalar(.32), Math.PI * .54);
  const lights = new Group();
  lights.name = "Greenware daylight";
  lights.add(sun, sun.target, fill);
  return {background, fog, lights, sun, fill};
}

// Where each level hands over to the next, in metres: where its detail draws the sidecar's pixels at VIEW.
export function switchDistances(sidecar) {
  const focal = VIEW.lines / 2 / Math.tan((VIEW.fov_deg / 2) * Math.PI / 180);
  return sidecar.levels.slice(0, -1).map((lv) => lv.detail_m * focal / sidecar.switch.detail_px);
}

// A level that blends holds each vertex's place in the next level. As a morph target it works with every material,
// both renderers, shadows and skinned meshes. At influence 0 the level draws as it always did.
function addBlend(mesh) {
  const g = mesh.geometry;
  if (!g.hasAttribute("_next_position")) return;
  g.morphAttributes.position = [g.getAttribute("_next_position")];
  g.morphAttributes.normal = [g.getAttribute("_next_normal")];
  g.morphTargetsRelative = false;
  const uv = g.getAttribute("uv"), next = g.getAttribute("_next_texcoord_0");
  if (uv && next) {
    const slide = new Float32Array(2 * uv.count);
    for (let i = 0; i < uv.count; i++) {
      slide[2 * i] = next.getX(i) - uv.getX(i);
      slide[2 * i + 1] = next.getY(i) - uv.getY(i);
    }
    if (slide.some(v => v !== 0)) g.setAttribute("greenwareUvSlide", new BufferAttribute(slide, 2));
  }
  for (const name of ["_next_position", "_next_normal", "_next_texcoord_0"]) g.deleteAttribute(name);
  mesh.updateMorphTargets();
}

// A morph target moves positions and normals only. Move the texture with them, or it would smear as corners slide.
// A mesh without the attribute reads zero, so a material shared with other meshes draws those as before.
const slidTextures = new WeakSet();
function slideTexture(material) {
  if (!material || slidTextures.has(material) || material.isNodeMaterial
      || !Object.values(material).some(v => v?.isTexture)) return;
  slidTextures.add(material);
  const patch = material.onBeforeCompile, key = material.customProgramCacheKey();
  material.onBeforeCompile = function (shader, renderer) {
    patch.call(this, shader, renderer);
    shader.vertexShader = shader.vertexShader
      .replace("void main() {", "attribute vec2 greenwareUvSlide;\nvoid main() {")
      .replace("#include <uv_vertex>", `#ifdef USE_MORPHTARGETS
        vec2 greenwareUv = uv + greenwareUvSlide * morphTargetInfluences[ 0 ];
        #define uv greenwareUv
      #endif
      #include <uv_vertex>
      #undef uv`);
  };
  material.customProgramCacheKey = () => key + "greenware-uv-slide";
  material.needsUpdate = true;
}

// How far each bone's skin lies from that bone's own head, by bone index, in the bone's units. Copies of a figure share
// their geometry, so they share this. A level that blends counts both places of each vertex. Shapes stored as
// offsets, such as a face's, count as if all of them were fully on.
const skinReach = new WeakMap();
function reachOfSkin(mesh) {
  const g = mesh.geometry, { boneInverses } = mesh.skeleton;
  const known = skinReach.get(g);
  if (known && known.bind.equals(mesh.bindMatrix) && known.boneInverses.length === boneInverses.length &&
      known.boneInverses.every((m, i) => m.equals(boneInverses[i]))) return known.reach;
  const reach = new Float64Array(boneInverses.length).fill(-1);
  const toBone = boneInverses.map(m => new Matrix4().multiplyMatrices(m, mesh.bindMatrix));
  const { skinIndex, skinWeight, position } = g.attributes, v = new Vector3();
  const shapes = g.morphAttributes.position ?? [], offsets = g.morphTargetsRelative ? shapes : [];
  const places = g.morphTargetsRelative ? [position] : [position, ...shapes];
  for (let i = 0; i < position.count; i++) {
    let moved = 0;
    for (const offset of offsets) moved += v.fromBufferAttribute(offset, i).length();
    for (let k = 0; k < 4; k++) {
      if (!(skinWeight.getComponent(i, k) > 0)) continue;
      const bone = skinIndex.getComponent(i, k), to = toBone[bone], more = moved && moved * to.getMaxScaleOnAxis();
      for (const place of places) {
        reach[bone] = Math.max(reach[bone], v.fromBufferAttribute(place, i).applyMatrix4(to).length() + more);
      }
    }
  }
  skinReach.set(g, { bind: mesh.bindMatrix.clone(), boneInverses: boneInverses.map(m => m.clone()), reach });
  return reach;
}

// The bones that carry a mesh's skin, each after its parent, with the place of that parent in the list. The first is
// the top one: every vertex hangs from it. Null for a skeleton with more than one root, which Greenware never writes.
function carriers(mesh) {
  const { bones } = mesh.skeleton, reach = reachOfSkin(mesh);
  const at = new Map(bones.map((bone, i) => [bone, i]));
  const needed = new Set();
  for (const [bone, i] of at) if (reach[i] >= 0) for (let b = bone; at.has(b); b = b.parent) needed.add(b);
  const children = new Map();
  for (const bone of needed) {
    const parent = needed.has(bone.parent) ? bone.parent : null;
    children.set(parent, [...children.get(parent) ?? [], bone]);
  }
  if (children.get(null)?.length !== 1) return null;
  let [top] = children.get(null);
  while (reach[at.get(top)] < 0 && children.get(top)?.length === 1) [top] = children.get(top);
  const list = [{ bone: top, up: -1, skin: Math.max(0, reach[at.get(top)]) }];
  for (let i = 0; i < list.length; i++) {
    for (const bone of children.get(list[i].bone) ?? []) list.push({ bone, up: i, skin: Math.max(0, reach[at.get(bone)]) });
  }
  return list;
}

// three.js measures a skinned mesh once, in the pose it first draws or picks. Its bones then carry it out of that
// sphere, and it vanishes in the middle of the view and cannot be clicked. Here the sphere follows the bones: its
// centre is the top bone that carries the skin, and its radius is how far the skin could reach from there with every
// joint held straight. A vertex lies between the places its bones take it to, so no turn of any joint leaves the sphere.
const following = new WeakSet(), drawn = new Matrix4();
function followBones(mesh) {
  if (following.has(mesh)) return;
  following.add(mesh);
  const sphere = new Sphere();
  let own = null, list = null, skeleton = null, far = null;
  const measure = () => {
    if (skeleton !== mesh.skeleton) {
      skeleton = mesh.skeleton;
      list = carriers(mesh);
      far = new Float64Array(list?.length ?? 0);
    }
    if (!list) return null;
    for (let i = 0; i < list.length; i++) far[i] = list[i].skin;
    for (let i = list.length - 1; i > 0; i--) {
      const { bone: { position: p, scale: s }, up } = list[i];
      far[up] = Math.max(far[up], Math.sqrt(p.x * p.x + p.y * p.y + p.z * p.z) +
        far[i] * Math.max(Math.abs(s.x), Math.abs(s.y), Math.abs(s.z)));
    }
    // The bones are in the world. three.js takes the sphere in the mesh's own space and widens it by the mesh's
    // largest scale, so divide by that, or a figure stretched one way would get far too wide a sphere.
    const top = list[0].bone.matrixWorld, toMesh = mesh.bindMatrixInverse;
    sphere.center.setFromMatrixPosition(top).applyMatrix4(toMesh);
    sphere.radius = far[0] * top.getMaxScaleOnAxis() * drawn.multiplyMatrices(mesh.matrixWorld, toMesh).getMaxScaleOnAxis() /
      (mesh.matrixWorld.getMaxScaleOnAxis() || 1);
    return sphere;
  };
  Object.defineProperties(mesh, {
    // A sphere the project sets itself is kept. Setting null goes back to following the bones.
    boundingSphere: { configurable: true, enumerable: true, get: () => own ?? measure(), set(value) { own = value; } },
    clone: { configurable: true, writable: true, value(recursive) {
      const copy = Object.getPrototypeOf(this).clone.call(this, recursive);
      followBones(copy);
      copy.boundingSphere = own?.clone() ?? null;
      return copy;
    } },
  });
}

// Keep every figure under `root` visible and clickable wherever its bones go. loadBundle does this itself. Call it on
// a copy that ObjectLoader reopened, which comes back without it.
export function followFigures(root) {
  root.traverse(o => { if (o.isSkinnedMesh) followBones(o); });
  return root;
}

// Slide each level into the next one as the camera moves away, so the change between them does not show. Call it
// before every render. `over` is the last share of each level's range to blend in. Returns the current level and how
// far it has blended, from 0 to 1. An asset built without levels(..., blend=True) is left alone.
export function blendLevels(root, camera, { over = .35 } = {}) {
  if (!(over > 0 && over <= 1)) throw new RangeError("Give blendLevels an over above 0 and at most 1.");
  const blends = root.userData.greenware?.blend?.levels ?? [];
  if (!root.isLOD || !blends.length) return { level: 0, blended: 0 };
  // As THREE.LOD measures it.
  const away = new Vector3().setFromMatrixPosition(camera.matrixWorld)
    .distanceTo(new Vector3().setFromMatrixPosition(root.matrixWorld)) / camera.zoom;
  let now = { level: 0, blended: 0 };
  root.levels.forEach(({ object, distance }, i) => {
    const end = root.levels[i + 1]?.distance;
    let blended = 0;
    if (end !== undefined && blends.includes(object.userData.greenwareLevel)) {
      const band = over * (end - distance);
      blended = Math.min(1, Math.max(0, band > 0 ? 1 - (end - away) / band : 0));
      object.traverse(o => {
        if (o.morphTargetInfluences?.length !== 1) return;
        o.morphTargetInfluences[0] = blended;
        if (o.geometry.hasAttribute("greenwareUvSlide")) [o.material].flat().forEach(slideTexture);
      });
    }
    if (away >= distance) now = { level: i, blended };
  });
  return now;
}

export async function loadSidecar(bundleUrl, sidecarName, pin) {
  const res = await fetch(new URL(sidecarName, bundleUrl));
  if (!res.ok) throw new Error(`no sidecar at ${sidecarName}`);
  const raw = await res.arrayBuffer();
  const side = JSON.parse(new TextDecoder().decode(raw));
  if (pin) pin.raw = raw;
  return checkedSidecar(side);
}

function checkedSidecar(side) {
  if (Object.prototype.hasOwnProperty.call(side, "failed")) {
    const rows = side.failed;
    if (!Array.isArray(rows) || !rows.length || !rows.every((row) =>
      typeof row?.target === "string" && row.target && typeof row.message === "string" && row.message)) {
      throw new Error("BAD_BUNDLE: damaged failed-build marker. Rebuild from the original program.");
    }
    throw new Error(`FAILED_BUNDLE: ${side.asset} is what a build drew when it missed its targets: ` +
      rows.map((r) => r.message).join("; ") + ". Review with picture or measure, then build again after fixing the targets.");
  }
  return side;
}

// Fetch one GLB, take the SHA-256 and byte length of the very bytes fetched, and give those bytes to the loader.
// Returns { gltf, loaded: { file, sha256, bytes } }. sha256 is null where the page has no Web Crypto (a page
// served over plain http from another machine): the file still loads.
export async function loadGlb(loader, url, verify) {
  const res = await fetch(url, { headers: loader.requestHeader || {},
                                 credentials: loader.withCredentials ? "include" : "same-origin" });
  if (!res.ok) throw new Error(`could not fetch ${url}: ${res.status}`);
  const data = await res.arrayBuffer();
  let sha256 = null;
  if (globalThis.crypto && crypto.subtle) {
    const digest = new Uint8Array(await crypto.subtle.digest("SHA-256", data));
    sha256 = Array.from(digest, (b) => b.toString(16).padStart(2, "0")).join("");
  }
  const base = loader.resourcePath || new URL(".", url).href;
  if (verify) verify(data, sha256);
  const gltf = await loader.parseAsync(data, base);
  const file = decodeURIComponent(new URL(url).pathname.split("/").pop());
  return { gltf, loaded: { file, sha256, bytes: data.byteLength } };
}

// The name a project maps a role by: the role, and `<role>_TwoSided` where both faces are drawn. (The same names as
// importers/shared/greenware_roles.py.)
export function roleMaterialName(role, twoSided) {
  if (twoSided) return role + "_TwoSided";
  return /_(TwoSided|OneSided)$/i.test(role) ? role + "_OneSided" : role;
}

// The GLB's own plain material for each geometry, kept while the geometry is, which every clone of an asset shares;
// and each by uuid, so a copy through ObjectLoader, whose geometry is its own, finds it while the asset is loaded.
const plain = new WeakMap();
const plains = new Map();
const rebindBehaviour = Symbol.for("greenware.rebindBehaviour");

function visitOwned(root, visit) {
  function walk(node) {
    if (node !== root && node.userData.greenware) return;
    visit(node);
    for (const child of node.children) walk(child);
  }
  walk(root);
}

function slots(root) {
  const found = [];
  visitOwned(root, (o) => { if (o.isMesh && o.userData.greenwareSlot) found.push(o); });
  return found;
}

function addSlots(level) {
  level.traverse((o) => {
    if (!o.isMesh) return;
    const m = o.material;
    const role = roleMaterialName(m.userData.greenware_role ?? m.name, m.side === DoubleSide);
    plain.set(o.geometry, m);
    plains.set(m.uuid, new WeakRef(m));
    o.userData.greenwareSlot = { slot: m.name, role, plain: m.uuid, bound: m.uuid };
  });
}

// Bind the project's materials to an asset loadBundle gave, or to a clone of one: `roles` is an object of role names
// and materials, { bark: myBark, leaf_TwoSided: myLeaf }. Call it again whenever `roles` changes. A role with no
// material keeps the asset's own plain one, and is in the list returned; a material the project put on a mesh itself
// stays.
export function bindRoles(root, roles = {}) {
  for (const [name, m] of Object.entries(roles)) {
    if (!m?.isMaterial) throw new TypeError(`greenware: roles.${name} is ${m}, not a three.js material`);
  }
  const unmapped = new Set();
  for (const o of slots(root)) {
    const s = o.userData.greenwareSlot;
    const refresh = o.material?.[rebindBehaviour];
    if (!refresh && o.material && o.material.uuid !== s.bound) continue;
    const mine = Object.hasOwn(roles, s.role) ? roles[s.role] : undefined;
    if (!mine) unmapped.add(s.role);
    const own = mine || plain.get(o.geometry) || plains.get(s.plain)?.deref();
    if (!own) {
      console.warn(`greenware: ${root.name}: ${s.slot} keeps ${o.material?.name}: the asset's own plain material for `
                   + `${s.role} is no longer loaded, so load the asset again to go back to it`);
      continue;
    }
    o.material = refresh ? refresh(root.userData.greenware, o, own, true) : own;
    s.bound = own.uuid;
  }
  return (root.userData.greenwareUnmapped = [...unmapped].sort());
}

// Where a slot is, to find it again in the same asset loaded again: its level, its moving part and its name.
function slotPlace(o) {
  let level, joint = "", clothing;
  for (let p = o; p; p = p.parent) {
    if (p.userData.greenware) break;
    if (!joint && p.userData.greenwareJoint) joint = p.name;
    clothing ??= p.userData.greenwareSwapSlot?.name;
    level ??= p.userData.greenwareLevel;
  }
  let state;
  for (let p = o; p && !p.userData.greenware; p = p.parent) state ??= p.userData.greenwareDamage;
  return JSON.stringify([level, joint, clothing, state, o.userData.greenwareSlot.slot]);
}

function clothingLevel(object) {
  for (let p = object; p; p = p.parent) {
    if (p.userData.greenwareLevel !== undefined) return p.userData.greenwareLevel;
  }
  return 0;
}

// Toggle the complete outfit even if a level is hidden by the distance switch.
export function setSlotVisible(root, name, visible) {
  let changed = 0;
  visitOwned(root, o => {
    if (o.userData.greenwareSwapSlot?.name === name) {
      o.visible = visible;
      changed++;
    }
  });
  return changed;
}

// Select a named state on all levels, even the ones outside the current distance range.
export function setDamage(root, name) {
  const pieces = [];
  visitOwned(root, o => {
    if (o.userData.greenwareDamage !== undefined) pieces.push(o);
  });
  if (!pieces.some(o => o.userData.greenwareDamage === name)) {
    throw new Error("Unknown damage state " + name + ". Keep the current placement and use a name from gameplay.damage.");
  }
  for (const piece of pieces) piece.visible = piece.userData.greenwareDamage === name;
  root.userData.greenwareDamageState = name;
}

// Each control has one owned node per level. Resolve the entire chain before
// writing to any node, including when a placement came from ObjectLoader.
function jointFrames(root, joint, value) {
  const side = root.userData.greenware;
  const unit = joint.kind === "hinge" ? "degrees" : "metres";
  const [lo, hi] = joint.limits;
  if (!Number.isFinite(value) || value < lo || value > hi) {
    throw new RangeError(`Joint ${joint.key} takes ${lo} to ${hi} ${unit}. Keep the previous pose.`);
  }
  const [x, y, z] = joint.axis;
  const axis = new Vector3(x, z, -y).normalize();
  const levels = new Map();
  for (const level of root.children) {
    const i = level.userData.greenwareLevel;
    if (i === undefined) continue;
    const invalid = () => {
      throw new Error(`Missing or changed joint ${joint.key} on level ${i}. Keep the placement and restore its original hierarchy.`);
    };
    if (!Number.isInteger(i) || i < 0 || i >= side.levels.length || levels.has(i)) invalid();
    const parts = new Map();
    visitOwned(level, node => {
      if (!node.userData.greenwareJoint) return;
      const key = node.userData.greenwareJointKey;
      if (parts.has(key)) invalid();
      parts.set(key, node);
    });
    const node = parts.get(joint.key);
    let child = node;
    for (let spec = joint; ; ) {
      if (!child || child.name !== spec.node) invalid();
      if (spec.parent === side.asset) {
        if (child.parent !== level.children[0] || child.parent.name !== side.asset) invalid();
        break;
      }
      spec = side.joints.find(j => j.node === spec.parent);
      if (!spec || child.parent !== parts.get(spec.key)) invalid();
      child = child.parent;
    }
    const rest = node.userData.greenwareJointRest;
    if (!Array.isArray(rest) || rest.length !== 10 || !rest.every(Number.isFinite)) invalid();
    const p = new Vector3().fromArray(rest);
    const q = new Quaternion().fromArray(rest, 3);
    const s = new Vector3().fromArray(rest, 7);
    if (Math.abs(q.lengthSq() - 1) > 1e-5 || !s.x || !s.y || !s.z) invalid();
    q.normalize();
    if (joint.kind === "hinge") q.multiply(new Quaternion().setFromAxisAngle(axis, value * Math.PI / 180));
    else p.addScaledVector(axis.clone().applyQuaternion(q), value);
    levels.set(i, {node, p, q, s});
  }
  if (!levels.size || levels.size !== side.levels.length) {
    throw new Error("Missing a far level. Reimport the complete asset before changing its pose.");
  }
  return levels;
}

// Absolute angle in degrees or distance in metres in the part's own frame.
// Level zero also carries the sockets and collision objects.
export function setJoint(root, key, value) {
  const joint = root.userData.greenware?.joints?.find(j => j.key === key);
  if (!joint) throw new Error("Unknown joint " + key + ". Use a key from this asset's joints.");
  const frames = jointFrames(root, joint, value);
  for (const {node, p, q, s} of frames.values()) {
    node.position.copy(p);
    node.quaternion.copy(q);
    node.scale.copy(s);
    node.updateMatrix();
  }
  const poses = {...root.userData.greenwarePose, [key]: value};
  if (value === 0) delete poses[key];
  root.userData.greenwarePose = poses;
  return frames.size;
}

function keepPose(previous, root) {
  const joints = previous.userData.greenware.joints ?? [];
  const poses = previous.userData.greenwarePose ?? {};
  // Pre-control imports have neither rest frames nor a saved pose.
  let managed = previous.userData.greenwarePose !== undefined;
  if (joints.length && !managed) visitOwned(previous, o => {
    if (o.userData.greenwareJointRest || o.userData.greenwareJointKey) managed = true;
  });
  if (!managed) return;
  for (const joint of joints) {
    const value = Object.hasOwn(poses, joint.key) ? poses[joint.key] : 0;
    for (const {node, p, q, s} of jointFrames(previous, joint, value).values()) {
      const matrix = new Matrix4().compose(p, q, s);
      if (!(node.position.distanceTo(p) <= 1e-5 && node.scale.distanceTo(s) <= 1e-5 &&
          Math.abs(node.quaternion.lengthSq() - 1) <= 1e-5 && node.quaternion.clone().normalize().angleTo(q) <= 1e-5 &&
          (node.matrixAutoUpdate || node.matrix.elements.every((v,i) => Math.abs(v - matrix.elements[i]) <= 1e-5)))) {
        throw new Error(`Joint ${joint.key} has a manual pose. Keep this placement or use setJoint to choose its pose before revising.`);
      }
    }
  }
  for (const [key, value] of Object.entries(poses)) {
    const before = joints.find(j => j.key === key);
    const after = root.userData.greenware.joints?.find(j => j.key === key);
    if (!before || !after || before.kind !== after.kind || before.parent !== after.parent ||
        before.axis.some((v, i) => Math.abs(v - after.axis[i]) > 1e-6)) {
      throw new Error(`Joint ${key} changed. Keep the placement or reset its pose with setJoint before revising.`);
    }
    setJoint(root, key, value);
  }
}

// Several primitives with the same address cannot safely inherit a single hand-picked material.
function uniqueSlots(meshes) {
  const byPlace = new Map();
  for (const mesh of meshes) {
    const key = slotPlace(mesh);
    byPlace.set(key, byPlace.has(key) ? null : mesh);
  }
  return byPlace;
}

function keepChoices(previous, root) {
  keepPose(previous, root);
  const selected = previous.userData.greenwareDamageState;
  if (selected !== undefined) setDamage(root, selected);
  const before = slots(previous);
  const existing = uniqueSlots(before), incoming = uniqueSlots(slots(root));
  for (const prior of before) {
    const {material} = prior;
    const {bound, slot} = prior.userData.greenwareSlot;
    if (!material || material.uuid === bound) continue;
    const key = slotPlace(prior), target = incoming.get(key);
    if (!existing.get(key) || !target) {
      throw new Error(`Material override on ${slot} needs exactly one matching surface in both revisions. `
        + "Keep the placement and load the new asset separately to transfer the override.");
    }
    const refresh = material[rebindBehaviour];
    target.material = refresh ? refresh(root.userData.greenware, target, target.material) : material;
    // A role may temporarily use this exact project material. Keep the transferred choice
    // independent until the game clears it and calls bindRoles again.
    if (!refresh && material.uuid === target.userData.greenwareSlot.bound) target.userData.greenwareSlot.bound = null;
  }
  const visibility = new Map();
  visitOwned(previous, (o) => {
    const swap = o.userData.greenwareSwapSlot;
    if (swap) visibility.set(clothingLevel(o) + "/" + swap.name, o.visible);
  });
  visitOwned(root, (o) => {
    const swap = o.userData.greenwareSwapSlot;
    if (swap) o.visible = visibility.get(clothingLevel(o) + "/" + swap.name)
      ?? visibility.get("0/" + swap.name) ?? o.visible;
  });
}

// `roles` binds the project's own materials (bindRoles). `previous` is the same asset as loaded before: the materials
// the project put on it itself are put on the new one too.
export async function loadBundle(bundleUrl, sidecarName, { loader = new GLTFLoader(), roles, previous } = {}) {
  const pin = {};
  const sidecar = await loadSidecar(bundleUrl, sidecarName, pin);
  if (sidecar.greenware === "scene-sidecar-1") {
    await setupCompression(loader, sidecar);
    if (previous) throw new Error("Keep your placed scene. Load the new scene separately to compare placements.");
    return loadScene(bundleUrl, sidecarName, pin.raw, sidecar, loader, roles);
  }
  // A first placement can be a mixed delivery too. Use the same inventory
  // and GLB link checks as the game's byte reader on every asset load.
  // Let makeAsset check fields and identity before the first file request.
  // Keep the caller's loader, headers and credentials for a project-owned URL.
  const read = async name => {
    if (name === sidecarName) return pin.raw;
    const res = await fetch(new URL(name, bundleUrl), {headers: loader.requestHeader || {},
      credentials: loader.withCredentials ? "include" : "same-origin"});
    if (!res.ok) throw new Error("BAD_BUNDLE: missing " + name +
      ". Keep the placement. Supply all files from one successful build.");
    return res.arrayBuffer();
  };
  let verified;
  return makeAsset(sidecar, async name => {
    verified ??= await embeddedAsset(read, sidecarName, checkedSidecar, loader);
    return verified.load(name);
  }, roles, previous);
}

// For games which already own the bytes. read(name) returns an ArrayBuffer or a typed array,
// optionally as a promise. Only the named sidecar, its inventory and the level GLBs are needed.
export async function loadBundleBytes(read, sidecarName, { roles, previous } = {}) {
  const { sidecar, load } = await embeddedAsset(read, sidecarName, checkedSidecar);
  return makeAsset(sidecar, load, roles, previous);
}

async function makeAsset(sidecar, load, roles, previous) {
  if (!Array.isArray(sidecar.levels) || !sidecar.levels.length) throw new Error("BAD_BUNDLE: rebuild the missing levels.");
  const used = new Set();
  const sliding = sidecar.behaviours?.some(b => b.name === "level_slide");
  for (const [name, field] of Object.entries(sidecar.values || {})) {
    const lane = field?.set + ":" + field?.channel;
    if (!Number.isInteger(field?.set) || field.set < 1 || field.set > (sliding ? 4 : 3) ||
        !["x", "y"].includes(field?.channel) || used.has(lane)) {
      throw new Error("BAD_BUNDLE: no usable value channel for " + name + ". Rebuild from the original program.");
    }
    used.add(lane);
  }
  if (previous && previous.userData.greenware?.asset !== sidecar.asset) {
    throw new Error("Keep the original placement. Supply the previous object of this same asset.");
  }
  const far = sidecar.levels.length > 1;
  const root = far ? new LOD() : new Group();
  const handOver = far ? switchDistances(sidecar) : [];
  root.name = sidecar.asset;
  if (sidecar.joints?.length) root.userData.greenwarePose = {};
  root.userData.greenware = sidecar;
  let rig;
  const level0Materials = new Map();
  root.userData.greenwareLoaded = []; // each GLB loaded: file, sha256, bytes (the matrix's receipt reports them)
  for (let i = 0; i < sidecar.levels.length; i++) {
    const { gltf, loaded } = await load(sidecar.levels[i].file);
    root.userData.greenwareLoaded.push(loaded);
    const level = gltf.scene;
    // GLTFLoader gives set 4 the lower-case fallback name texcoord_4.
    // Expose the same uvN spelling for every shader and every level.
    level.traverse(o => {
      const g = o.geometry;
      if (!o.isMesh) return;
      if (sidecar.shared_images) {
        const mats = Array.isArray(o.material) ? o.material : [o.material];
        if (i === 0) {
          for (const m of mats) if (m?.name && !level0Materials.has(m.name)) level0Materials.set(m.name, m);
        } else {
          const swapped = mats.map(m => (m?.name && level0Materials.has(m.name)) ? level0Materials.get(m.name) : m);
          o.material = Array.isArray(o.material) ? swapped : swapped[0];
        }
      }
      if (g.hasAttribute("texcoord_4")) {
        g.setAttribute("uv4", g.getAttribute("texcoord_4"));
        g.deleteAttribute("texcoord_4");
      }
      addBlend(o);
      if (sliding && [...used].some(key => !g.hasAttribute("uv" + key.split(":")[0]))) {
        throw new Error("BAD_BUNDLE: a level is missing a named value set. Rebuild from the original program.");
      }
    });
    level.name = i === 0 ? sidecar.asset : `${sidecar.asset}_L${i}`;
    level.userData.greenwareLevel = i;
    level.visible = i === 0;
    // GLTFLoader makes names unique, so the asset's root node, named like the scene, comes back renamed.
    // With swap slots (M1-51) each slot's skinned mesh is a root of the scene beside it, after it.
    if (level.children.length === 1 || sidecar.slots?.length) level.children[0].name = sidecar.asset;
    if (far && sidecar.skeleton) {
      // Keep the original bones and clips alive even while the first mesh is hidden.
      const duplicates = new Set();
      let bound = 0;
      level.traverse((mesh) => {
        if (!mesh.isSkinnedMesh) return;
        const local = mesh.skeleton;
        if (!rig && i === 0) rig = local;
        if (!rig || rig.bones.length !== local.bones.length ||
            local.bones.some((b, j) => rig.bones[j].name !== b.name ||
              !rig.boneInverses[j].equals(local.boneInverses[j]))) {
          throw new Error(`BAD_BUNDLE: level ${i} has a different skeleton. Rebuild the asset.`);
        }
        if (local !== rig) {
          mesh.bind(rig, mesh.bindMatrix);
          if (local.bones[0] !== rig.bones[0]) duplicates.add(local.bones[0]);
        }
        ++bound;
      });
      if (!bound) throw new Error(`BAD_BUNDLE: level ${i} has no skinned mesh.`);
      for (const bone of duplicates) bone.removeFromParent();
    }
    for (const s of sidecar.slots || []) {
      const node = level.getObjectByName(s.node);
      if (i && !node) continue; // a dropped garment
      if (!node) throw new Error(`level ${i} has no swap slot ${s.node}`);
      node.userData.greenwareSwapSlot = { name: s.name, groups: [...s.groups] };
    }
    for (const j of sidecar.joints || []) {
      const node = level.getObjectByName(j.node);
      if (!node) throw new Error(`level ${i} has no node ${j.node}`);
      const [x, y, z] = j.axis; // the program's frame (Z up) into glTF's (Y up), as three.js draws
      node.userData.greenwareJointKey = j.key;
      node.userData.greenwareJointRest = [...node.position.toArray(), ...node.quaternion.toArray(), ...node.scale.toArray()];
      node.userData.greenwareJoint = { kind: j.kind, axis: [x, z, -y], limits: [...j.limits] };
    }
    for (const a of i === 0 ? sidecar.attachments || [] : []) {
      const node = level.getObjectByName(a.node);
      if (!node) throw new Error(`level ${i} has no attachment point ${a.node}`);
      node.userData.greenwareAttachment = { name: a.name, role: a.role, part: a.part };
    }
    for (const state of sidecar.gameplay?.damage ?? []) {
      const piece = level.getObjectByName(state.node);
      if (!piece || (!piece.isMesh && !piece.getObjectByProperty("isMesh", true))) {
        throw new Error("BAD_BUNDLE: missing damage mesh " + state.node + ". Rebuild the bundle.");
      }
      piece.userData.greenwareDamage = state.name;
    }
    addSlots(level);
    if (i === 0 && gltf.animations.length) root.animations = gltf.animations;
    if (far) root.addLevel(level, i === 0 ? 0 : handOver[i - 1]);
    else root.add(level);
  }
  const gameplay = sidecar.gameplay || {};
  if (gameplay.damage?.length) setDamage(root, gameplay.damage[0].name);
  const kept = {};
  for (const key of ["surface", "mass_kg", "project"]) if (key in gameplay) kept[key] = gameplay[key];
  if (Object.keys(kept).length) root.userData.greenwareGameplay = kept;
  if ((gameplay.collision || []).length) {
    const holder = collisionObject(gameplay);
    root.add(holder);
    const bones = new Map();
    const joints = new Map();
    root.children[0].traverse((o) => {
      if (o.isBone) bones.set(o.name, o);
      if (o.userData.greenwareJoint) joints.set(o.name, o);
    });
    for (const [i, object] of [...holder.children].entries()) {
      const { bone, node } = gameplay.collision[i];
      if (!bone && !node) continue;
      const parent = bone ? bones.get(bone) : joints.get(node);
      if (!parent) throw new Error(`missing parent ${bone || node} for collider ${object.name}`);
      parent.attach(object);
      object.visible = false;
    }
  }
  const unmapped = bindRoles(root, roles);
  if (roles && unmapped.length) {
    console.info(`greenware: ${sidecar.asset}: no material for ${unmapped.join(", ")}: the asset's own plain ones are kept`);
  }
  if (previous) keepChoices(previous, root);
  return followFigures(root);
}

// A point or direction from the program's frame (Z up) into glTF's (Y up), as three.js draws.
// Load the scene GLB once. GLTFLoader instances the geometry and creates separate bones for each placement.
// Keep the file's node names and mesh indices, since the loader sanitizes names and may add suffixes.
async function loadScene(base, filename, raw, side, loader, roles) {
  const name = side.scene;
  if (!/^[A-Za-z][A-Za-z0-9_-]{0,63}$/.test(name) || filename !== `${name}.scene.gw.json` ||
      side.glb !== `${name}.scene.glb` || side.files !== `${name}.scene.files.json`) {
    throw new Error("BAD_BUNDLE: invalid scene paths. Rebuild the original scene program.");
  }
  if (!globalThis.crypto?.subtle) throw new Error("Use localhost or HTTPS to verify the scene files.");
  const hash = new Uint8Array(await crypto.subtle.digest("SHA-256", raw));
  const digest = Array.from(hash, (b) => b.toString(16).padStart(2, "0")).join("");
  const inventory = await (await fetch(new URL(side.files, base))).json();
  if (inventory.greenware !== "scene-files-1" || inventory.scene !== name || inventory.files[filename] !== digest) {
    throw new Error("BAD_BUNDLE: the scene sidecar changed. Rebuild the original scene program.");
  }
  const { gltf, loaded } = await loadGlb(loader, new URL(side.glb, base).href, (data, sha256) => {
    if (inventory.files[side.glb] !== sha256) throw new Error("BAD_BUNDLE: scene GLB differs from its inventory.");
    checkEmbedded(data, filename, digest, side.compression);
  });
  const root = gltf.scene;
  root.userData.greenware = side;
  root.userData.greenwareLoaded = [loaded];
  root.name = gltf.parser.json.scenes[gltf.parser.json.scene].name;
  root.traverse((object) => {
    const ref = gltf.parser.associations.get(object);
    if (ref?.nodes !== undefined) {
      object.name = gltf.parser.json.nodes[ref.nodes].name;
      object.userData.greenwareNode = ref.nodes;
    }
    if (ref?.meshes !== undefined) object.userData.greenwareMesh = ref.meshes;
  });
  const roots = new Map(root.children.map((o) => [o.userData.greenwareNode, o]));
  const keys = new Set();
  for (const [i, p] of side.placements.entries()) {
    const asset = side.assets[p.asset];
    const anchor = roots.get(p.node);
    if (p.key !== undefined) {
      if (typeof p.key !== "string" || !/^[A-Za-z][A-Za-z0-9_-]{0,63}$/.test(p.key)
          || keys.has(p.key.toLowerCase())) throw new Error(`Invalid or duplicate scene key at placement ${i}.`);
      keys.add(p.key.toLowerCase());
    }
    if (!anchor || anchor.name !== (p.key ?? `${asset.asset}.${i}`)) throw new Error(`Missing scene placement ${i}.`);
    anchor.userData.greenwarePlacement = { index: i, asset: asset.asset, bundle: asset.bundle,
      ...(p.key !== undefined ? { key: p.key } : {}) };
    roots.delete(p.node);
    const skins = Object.entries(p.slots ?? {});
    if (p.mesh_node !== undefined) skins.unshift([null, p.mesh_node]);
    for (const [slot, node] of skins) {
      const holder = roots.get(node);
      const suffix = slot?.toLowerCase() === "mesh" ? `slot.${slot}` : slot ?? "mesh";
      if (!holder || holder.name !== `${anchor.name}.${suffix}`) throw new Error(`Missing skin on ${anchor.name}.`);
      let linked = false;
      holder.traverse((object) => {
        if (!object.isSkinnedMesh) return;
        if (!object.skeleton.bones.length || !object.skeleton.bones.every((b) => anchor.getObjectById(b.id) === b)) {
          throw new Error(`Wrong skeleton for ${holder.name}. Rebuild the scene.`);
        }
        linked = true;
      });
      if (!linked) throw new Error(`No skinned geometry on ${holder.name}.`);
      holder.userData.greenwareSkinFor = p.node;
      if (slot !== null) holder.userData.greenwareSwapSlot = { name: slot, placement: i };
      roots.delete(node);
    }
  }
  if (roots.size) throw new Error("Unrecognized scene roots. Rebuild the scene.");
  addSlots(root);
  const doc = gltf.parser.json;
  const editable = doc.nodes.length === side.placements.length && doc.meshes?.length === side.assets.length &&
    !doc.skins?.length && !doc.animations?.length && side.placements.every(p => {
      const node = doc.nodes[p.node];
      return p.key && node?.mesh === p.asset && !node.children?.length && p.mesh_node === undefined && !p.slots;
    });
  const baseline = root.userData.greenwareSurfaces = {geometry:{}, material:{}, editable};
  for (const o of editable ? root.children : []) {
    const p = o.userData.greenwarePlacement;
    if (!p?.key || side.placements[p.index].mesh_node !== undefined) continue;
    p.rest = new Matrix4().compose(o.position, o.quaternion, o.scale).toArray();
    p.surfaces = [];
    for (const m of o.isMesh ? [o] : o.children.filter(child => child.isMesh)) {
      const slot = m.userData.greenwareSlot;
      m.userData.greenwareSurface = p.key;
      baseline.geometry[m.geometry.uuid] ??= geometryState(m.geometry);
      baseline.material[slot.plain] ??= surfaceState(m.material);
      p.surfaces.push({slot:slot.slot, geometry:m.geometry.uuid, plain:slot.plain});
    }
  }
  bindRoles(root, roles);
  followFigures(root);
  root.updateMatrixWorld(true);
  return root;
}

// Record the original plain material in serializable form. An editor may
// change it in place without assigning another UUID. Texture pixels stay in
// their own resources. This snapshot records the bindings.
function surfaceState(m) {
  const meta = {textures:{}, images:{}};
  for (const prop of Object.values(m)) {
    if (prop?.isTexture) meta.images[prop.source.uuid] = {uuid:prop.source.uuid};
  }
  const data = m.toJSON(meta);
  delete data.metadata;
  const sorted = object => Object.keys(object).sort().map(key => [key, object[key]]);
  const textures = sorted(meta.textures).map(([id, value]) => {
    const {metadata, image, ...settings} = value;
    return [id, sorted(settings)];
  });
  return JSON.stringify([sorted(data), textures]);
}

// A UUID survives edits to a BufferGeometry. Detect those edits once per
// shared resource, including custom vertex data, after an ObjectLoader save.
// This synchronous change detector is separate from the SHA-256 file check.
function geometryState(g) {
  const bits = new DataView(new ArrayBuffer(8));
  let a = 0x811c9dc5, b = 0x9e3779b9;
  function attribute(attr) {
    const array = attr.array;
    const stride = attr.isInterleavedBufferAttribute ? attr.data.stride : attr.itemSize;
    const offset = attr.isInterleavedBufferAttribute ? attr.offset : 0;
    for (let i = 0; i < attr.count; i++) {
      for (let j = 0; j < attr.itemSize; j++) {
        const v = array[i * stride + j + offset];
        bits.setFloat64(0, v === 0 ? 0 : v);
        const hi = bits.getUint32(0), lo = bits.getUint32(4);
        a = Math.imul(Math.imul(a ^ hi, 0x01000193) ^ lo, 0x01000193);
        b = Math.imul(b ^ lo ^ (b >>> 15), 0x85ebca6b) ^ hi;
      }
    }
    return [array.constructor.name, attr.count, attr.itemSize, attr.normalized];
  }
  const attrs = Object.keys(g.attributes).sort().map(name => [name, attribute(g.attributes[name])]);
  const morph = Object.keys(g.morphAttributes).sort().map(name => [name, g.morphAttributes[name].map(attribute)]);
  return JSON.stringify([attrs, morph, g.index && attribute(g.index), g.groups, g.drawRange, a, b]);
}

function keyedScene(root) {
  const side = root?.userData?.greenware;
  if (side?.greenware !== "scene-sidecar-1" || root.userData.greenwareSurfaces?.editable !== true ||
      side.placements.some(p => !p.key || p.mesh_node !== undefined || p.slots)) {
    throw new Error("Update a static scene with a unique key on every placement. Load other scenes separately.");
  }
  const keys = new Map(side.placements.map(p => [p.key, side.assets[p.asset].asset]));
  const baseline = root.userData.greenwareSurfaces;
  const inspected = new Map();
  const found = new Map();
  for (const item of root.children) {
    const p = item.userData.greenwarePlacement;
    if (!p) continue;
    if (found.has(p.key) || keys.get(p.key) !== p.asset || !p.rest || !p.surfaces?.length) {
      throw new Error("Restore one original placement for every key or import a fresh copy.");
    }
    const surfaces = new Map();
    for (const m of item.isMesh ? [item] : item.children) {
      if (m.userData.greenwareSurface !== p.key) continue;
      const slot = m.userData.greenwareSlot;
      if (!slot || !m.isMesh || m.isSkinnedMesh || surfaces.has(slot.slot) || !m.material?.isMaterial) {
        throw new Error("Ambiguous surface on " + p.key + ". Restore the imported surfaces.");
      }
      surfaces.set(slot.slot, m);
    }
    if (surfaces.size !== p.surfaces.length || p.surfaces.some(s => {
      const g = surfaces.get(s.slot)?.geometry;
      if (!g || g.uuid !== s.geometry || !baseline) return true;
      if (!inspected.has(g)) inspected.set(g, geometryState(g));
      return inspected.get(g) !== baseline.geometry[s.geometry];
    })) {
      throw new Error("Restore the original geometry for " + p.key + " before updating.");
    }
    found.set(p.key, {item, p, surfaces});
  }
  return {side, keys, found, baseline};
}

// Only geometry and unedited transforms come from the revision. Keep game
// objects and attached children alive, even after a Three ObjectLoader save.
export async function updateScene(placed, bundleUrl, sidecarName, options = {}) {
  const revision = await loadBundle(bundleUrl, sidecarName, options);
  // Inspect game state *after* loading. Do not overwrite changes made during I/O.
  const old = keyedScene(placed);
  const next = keyedScene(revision);
  if (old.side.scene !== next.side.scene || next.keys.size !== next.found.size) {
    throw new Error("Choose a complete revision of the same scene.");
  }
  const additions = [], changes = [];
  const inspected = new Map();
  const names = new Set(placed.children.map(o => o.name));
  for (const [key] of old.found) {
    if (!next.keys.has(key)) throw new Error("Move " + key + " out of the imported root before removing it.");
  }
  for (const [key, incoming] of next.found) {
    const prior = old.found.get(key);
    if (!prior) {
      if (old.keys.has(key) || names.has(key)) throw new Error("Restore the original placement or free the name " + key);
      additions.push(incoming.item);
      continue;
    }
    const {item, p, surfaces} = prior;
    if (p.asset !== incoming.p.asset || !!item.isMesh !== !!incoming.item.isMesh ||
        surfaces.size !== incoming.surfaces.size) {
      throw new Error("The asset or surface layout at " + key + " changed. Import a separate copy.");
    }
    const edits = [];
    for (const original of p.surfaces) {
      const current = surfaces.get(original.slot), newer = incoming.surfaces.get(original.slot);
      const slot = current.userData.greenwareSlot;
      if (!newer || slot.role !== newer.userData.greenwareSlot.role) {
        throw new Error("Resolve the changed surface " + original.slot + " on " + key + " before updating.");
      }
      const material = current.material;
      if (slot.plain === material.uuid && !inspected.has(material)) inspected.set(material, surfaceState(material));
      const local = material.uuid !== slot.bound ||
        (slot.bound === slot.plain && inspected.get(material) !== old.baseline.material[original.plain]);
      const retainedRole = options.roles === undefined && slot.bound !== slot.plain;
      edits.push({current, newer, local, retainedRole});
    }
    const matrix = new Matrix4().compose(item.position, item.quaternion, item.scale);
    const untouched = item.matrixAutoUpdate && matrix.elements.every((v, i) => Math.abs(v - p.rest[i]) < 1e-12);
    changes.push({item, incoming, edits, untouched});
  }
  for (const {item, incoming, edits, untouched} of changes) {
    for (const {current, newer, local, retainedRole} of edits) {
      current.geometry = newer.geometry;
      const slot = {...newer.userData.greenwareSlot};
      if (!local && !retainedRole) current.material = newer.material;
      if (retainedRole && !local) slot.bound = current.material.uuid;
      current.userData.greenwareSlot = slot;
      current.userData.greenwareMesh = newer.userData.greenwareMesh;
    }
    if (untouched) {
      item.position.copy(incoming.item.position);
      item.quaternion.copy(incoming.item.quaternion);
      item.scale.copy(incoming.item.scale);
    }
    item.userData.greenwareNode = incoming.item.userData.greenwareNode;
    item.userData.greenwareMesh = incoming.item.userData.greenwareMesh;
    item.userData.greenwarePlacement = incoming.p;
  }
  for (const child of additions) placed.add(child);
  for (const k of ["greenware", "greenwareLoaded", "greenwareUnmapped", "greenwareSurfaces"]) {
    placed.userData[k] = revision.userData[k];
  }
  placed.updateMatrixWorld(true);
  return placed;
}

function gl([x, y, z]) { return new Vector3(x, z, -y); }

// A turn whose own Y lies along `y`, and whose X is any direction square to it.
function alongY(y) {
  const side = Math.abs(y.x) < 0.9 ? new Vector3(1, 0, 0) : new Vector3(0, 0, 1);
  const x = new Vector3().crossVectors(side, y).normalize();
  return new Matrix4().makeBasis(x, y, new Vector3().crossVectors(x, y));
}

function collisionObject(gameplay) {
  const holder = new Object3D();
  holder.name = "collision";
  holder.visible = false;
  for (const s of gameplay.collision) {
    const o = new Object3D();
    o.name = s.group;
    const data = { shape: s.shape };
    if (s.shape === "box") {
      const x = gl(s.axes[0]).normalize();
      const y = gl(s.axes[1]).addScaledVector(x, -gl(s.axes[1]).dot(x)).normalize();
      o.quaternion.setFromRotationMatrix(new Matrix4().makeBasis(x, y, new Vector3().crossVectors(x, y)));
      o.position.copy(gl(s.center));
      data.size = [...s.size];
    } else if (s.shape === "capsule") {
      o.quaternion.setFromRotationMatrix(alongY(gl(s.axis).normalize()));
      o.position.copy(gl(s.center));
      data.radius = s.radius;
      data.length = s.length;
    } else if (s.shape === "hull") {
      data.points = s.points.map((p) => gl(p).toArray());
    } else {
      throw new Error(`collision shape ${s.shape} is not one this importer knows`);
    }
    if (gameplay.surface && s.group in gameplay.surface) data.surface = gameplay.surface[s.group];
    o.userData.greenwareCollision = data;
    holder.add(o);
  }
  return holder;
}
