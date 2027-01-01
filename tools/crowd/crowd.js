/**
 * A crowd in a few draws: one instanced mesh for each kind of person and level, and one material for all of them.
 *
 *   const crowd = new Crowd(readCrowd(await (await fetch('people.glb')).arrayBuffer()), people);
 *   scene.add(crowd.group);
 *   crowd.cheer(renderedSeconds, { x: 0, z: 12 });
 *   crowd.update(camera, heightInPixels, renderedSeconds); // every frame, before rendering
 *
 * It needs WebGPURenderer, which falls back to WebGL 2 by itself.
 */
import * as THREE from 'three/webgpu';
import {
  Fn, If, abs, acos, attribute, cameraViewMatrix, clamp, cos, cross, dot, exp, float, floor, length, max, mix, mod,
  normalize, select, sin, smoothstep, step, texture, uniform, uniformArray, varyingProperty, vec2, vec3, vec4,
} from 'three/tsl';
import { chooseLevel, inView } from './choose.js';

const FLOATS = 12; // for each copy: place and turn, seed, act, size, picture tiles, four packed tints
const PULSES = 4; // cheers that may overlap
const SKIN = 1, HAIR = 2, TOP = 3, INNER = 4, BOTTOM = 5, FEATURE = 8;
const ACTS = { still: 0, clap: 1, cheer: 2 };

/** Where the two pictures lie on a person, in metres from the neck joint. The README of the example gives them too. */
export const FRAMES = { face: { size: .23, eyes: .132, eyesDown: .42 }, garment: { half: .172, top: -.03, tall: .70 } };

const turn = Fn(([v, axis, angle]) => {
  const c = cos(angle), s = sin(angle);
  return v.mul(c).add(cross(axis, v).mul(s)).add(axis.mul(dot(axis, v)).mul(c.oneMinus()));
});
const unpack = Fn(([packed]) => { // 24 bits of a float, as a colour
  const rgb = vec3(floor(packed.div(65536)), mod(floor(packed.div(256)), 256), mod(packed, 256)).div(255);
  return rgb.mul(rgb); // stored as square roots, for finer dark steps
});

export const packTint = ([r, g, b]) => {
  const byte = (v) => Math.round(Math.sqrt(Math.min(Math.max(v, 0), 1)) * 255);
  return byte(r) * 65536 + byte(g) * 256 + byte(b);
};

export class Crowd {
  /**
   * `people` lists who stands where: { x, y, z, yaw, look, seed, size, act, top, bottom, skin, hair, face, garment }.
   * Tints are linear colours. `cuts` are the heights on screen, in pixels, below which the next level takes over.
   * `faces` and `garments` are optional pictures: { map, columns, rows }.
   */
  constructor(file, people, { cuts = [260, 90], margin = .1, faces = null, garments = null } = {}) {
    this.group = new THREE.Group();
    this.group.name = 'crowd';
    this.cuts = cuts;
    this.margin = margin;
    this.seen = { people: 0, draws: 0, triangles: 0, uploads: 0 };
    this.time = uniform(0);
    this.focus = uniform(new THREE.Vector3(0, 1, 0));
    this.pulses = Array.from({ length: PULSES }, () => new THREE.Vector4(-1e6, 0, 0, 0)); // start, strength, x, z
    this.nextPulse = 0;
    this.material = this.#material(file, faces, garments);
    this.#layOut(file, people);
  }

  /** Somebody scored. The nearest react first, each with a small delay of their own, and it dies away by itself. */
  cheer(time, { x = 0, z = 0, strength = 1 } = {}) {
    this.pulses[this.nextPulse].set(time, strength, x, z);
    this.nextPulse = (this.nextPulse + 1) % PULSES;
  }

  /** Draw only the first `count` people from the next update on. A new Crowd would have to build its shaders again. */
  limit(count) {
    this.count = Math.min(count, this.look.length);
    this.level.fill(-1, this.count);
  }

  #layOut(file, people) {
    const index = new Map(file.people.map((p, k) => [p.name, k]));
    const count = people.length;
    this.rows = new Float32Array(count * FLOATS);
    this.look = new Uint16Array(count);
    this.level = new Int8Array(count).fill(-1);
    this.count = count;
    this.balls = new Float32Array(count * 4); // middle and radius, with room for raised arms
    const wearing = new Array(file.people.length).fill(0);
    people.forEach((p, i) => {
      const look = index.get(p.look);
      if (look === undefined) throw new Error(`person ${i} has the look ${p.look}, which is not in the file`);
      const kind = file.people[look], size = p.size ?? 1;
      this.look[i] = look;
      wearing[look]++;
      this.rows.set([p.x, p.y, p.z, p.yaw, p.seed, ACTS[p.act] ?? 0, size * (kind.seated ? -1 : 1),
        (p.face ?? 0) + 64 * (p.garment ?? 0), packTint(p.top), packTint(p.bottom), packTint(p.skin), packTint(p.hair)],
      i * FLOATS);
      const reach = kind.height * size;
      this.balls.set([p.x, p.y + reach * .62, p.z, reach * .72], i * 4);
    });
    this.heights = file.people.map((p) => p.height);
    this.slots = file.people.map((person, look) => person.levels.map((level, n) => {
      const geometry = new THREE.InstancedBufferGeometry();
      const place = new THREE.InterleavedBuffer(level.place, 4), paint = new THREE.InterleavedBuffer(level.paint, 12);
      geometry.setIndex(new THREE.BufferAttribute(level.index, 1));
      geometry.setAttribute('position', new THREE.InterleavedBufferAttribute(place, 4, 0, true));
      for (const [k, name] of ['facing', 'colour', 'label'].entries()) {
        geometry.setAttribute(name, new THREE.InterleavedBufferAttribute(paint, 4, 4 * k, true));
      }
      const copies = new THREE.InstancedInterleavedBuffer(new Float32Array(Math.max(wearing[look], 1) * FLOATS), FLOATS, 1);
      copies.setUsage(THREE.DynamicDrawUsage);
      for (const [k, name] of ['stand', 'manner', 'tints'].entries()) {
        geometry.setAttribute(name, new THREE.InterleavedBufferAttribute(copies, 4, 4 * k));
      }
      const mesh = new THREE.Mesh(geometry, this.material);
      mesh.name = `${person.name}.${n}`;
      mesh.frustumCulled = false; // every copy is tested on its own below
      mesh.matrixAutoUpdate = false;
      mesh.visible = false;
      this.group.add(mesh);
      return { mesh, copies, list: new Int32Array(wearing[look]), count: 0, shown: 0, changed: false,
        triangles: level.index.length / 3 };
    }));
  }

  /** Choose who is drawn, and at which level. Lists that stay the same are not sent to the graphics card again. */
  update(camera, heightPx, time) {
    this.time.value = time;
    camera.updateMatrixWorld();
    const frustum = this.frustum ??= new THREE.Frustum(), planes = this.planes ??= new Float32Array(24);
    this.matrix ??= new THREE.Matrix4();
    frustum.setFromProjectionMatrix(this.matrix.multiplyMatrices(camera.projectionMatrix, camera.matrixWorldInverse),
      camera.coordinateSystem, camera.reversedDepth);
    frustum.planes.forEach((p, k) => planes.set([p.normal.x, p.normal.y, p.normal.z, p.constant], k * 4));
    const eye = camera.matrixWorld.elements, scale = heightPx * camera.projectionMatrix.elements[5] / 2;
    for (const levels of this.slots) for (const slot of levels) { slot.count = 0; slot.changed = false; }
    const { balls, look, level, rows } = this;
    for (let i = 0; i < this.count; i++) {
      const x = balls[i * 4], y = balls[i * 4 + 1], z = balls[i * 4 + 2];
      if (!inView(planes, x, y, z, balls[i * 4 + 3])) { level[i] = -1; continue; }
      const far = Math.hypot(x - eye[12], y - eye[13], z - eye[14]);
      const px = this.heights[look[i]] * Math.abs(rows[i * FLOATS + 6]) * scale / Math.max(far, .1);
      const n = level[i] = chooseLevel(px, this.cuts, level[i], this.margin);
      const slot = this.slots[look[i]][n];
      if (slot.list[slot.count] !== i) { slot.list[slot.count] = i; slot.changed = true; }
      slot.count++;
    }
    const seen = { people: 0, draws: 0, triangles: 0, uploads: 0 };
    for (const levels of this.slots) for (const slot of levels) {
      const { mesh, copies, list, count } = slot;
      if (count && (slot.changed || count > slot.shown)) {
        for (let k = 0; k < count; k++) {
          const from = list[k] * FLOATS;
          for (let f = 0; f < FLOATS; f++) copies.array[k * FLOATS + f] = rows[from + f];
        }
        copies.clearUpdateRanges();
        copies.addUpdateRange(0, count * FLOATS);
        copies.needsUpdate = true;
        seen.uploads++;
      }
      slot.shown = count;
      mesh.visible = count > 0;
      mesh.geometry.instanceCount = count;
      seen.people += count;
      seen.draws += count > 0 ? 1 : 0;
      seen.triangles += count * slot.triangles;
    }
    this.seen = seen;
  }

  #material(file, faces, garments) {
    const material = new THREE.MeshLambertNodeMaterial();
    const label = attribute('label', 'vec4'), manner = attribute('manner', 'vec4'), stand = attribute('stand', 'vec4');
    const code = label.x.mul(255).add(.5).floor(), matter = mod(code, 16), limb = floor(code.div(16));
    const follow = label.y.mul(255 / 127), seated = step(manner.z, 0), size = abs(manner.z), seed = manner.x;
    const rest = attribute('position', 'vec4').xyz.mul(file.reach);
    const joint = (name) => {
      const of = (sits) => new THREE.Vector3(...(file.people.find((p) => p.seated === sits) ?? file.people[0]).joints[name]);
      return mix(uniform(of(false)), uniform(of(true)), seated);
    };
    const neck = joint('neck'), pulses = uniformArray(this.pulses, 'vec4');
    const vNormal = varyingProperty('vec3', 'crowdNormal'), vColour = varyingProperty('vec3', 'crowdColour');
    const vFace = varyingProperty('vec4', 'crowdFace'), vGarment = varyingProperty('vec3', 'crowdGarment');

    material.positionNode = Fn(() => {
      const t = this.time, own = seed.mul(6.2832);
      // How excited this person is now: each cheer reaches them after a moment, and fades.
      const energy = float(0).toVar();
      for (let k = 0; k < PULSES; k++) {
        const pulse = pulses.element(k);
        const wait = mod(seed.mul(7.31), 1).mul(.7).add(length(stand.xz.sub(pulse.zw)).div(40));
        const age = t.sub(pulse.x).sub(wait);
        energy.addAssign(smoothstep(0, .35, age).mul(exp(max(age.sub(1.1), 0).div(-1.3))).mul(pulse.y));
      }
      energy.assign(clamp(energy, 0, 1));
      const claps = step(.5, manner.y).mul(step(manner.y, 1.5)), cheers = step(1.5, manner.y);

      const p = rest.toVar(), n = attribute('facing', 'vec4').xyz.mul(255).toVar();
      n.assign(n.sub(step(127.5, n).mul(256)).div(127)); // the stream holds signed bytes

      If(limb.greaterThan(1.5), () => {
        // Arms: point the upper arm and the forearm, as if this were always the left one.
        const side = select(limb.greaterThan(2.5), float(-1), float(1)), mirror = vec3(side, 1, 1);
        const shoulder = joint('shoulder'), elbow = joint('elbow');
        const upper = normalize(elbow.sub(shoulder)), fore = normalize(joint('wrist').sub(elbow));
        const beat = sin(t.mul(seed.mul(4).add(12)).add(own));
        const wave = sin(t.mul(seed.mul(3).add(7)).add(own));
        const clap = energy.mul(claps), up = energy.mul(cheers);
        const toUpper = normalize(mix(mix(upper, vec3(.12, -.85, .45), clap), vec3(.75, .75, .25), up)).toVar();
        const toFore = normalize(mix(mix(fore, vec3(beat.mul(.16).sub(.5), .2, .75), clap),
          vec3(wave.mul(.22), .95, .35), up)).toVar();
        const about = cross(upper, toUpper).toVar(), bend = acos(clamp(dot(upper, toUpper), -1, 1)).toVar();
        about.divAssign(max(length(about), 1e-5));
        const back = turn(toFore, about, bend.negate()).toVar();
        const hinge = cross(fore, back).toVar(), fold = acos(clamp(dot(fore, back), -1, 1)).toVar();
        hinge.divAssign(max(length(hinge), 1e-5));
        const early = clamp(follow, 0, 1), late = clamp(follow.sub(1), 0, 1);
        p.mulAssign(mirror);
        n.mulAssign(mirror);
        p.assign(turn(p.sub(elbow), hinge, fold.mul(late)).add(elbow));
        n.assign(turn(n, hinge, fold.mul(late)));
        p.assign(turn(p.sub(shoulder), about, bend.mul(early)).add(shoulder));
        n.assign(turn(n, about, bend.mul(early)));
        p.mulAssign(mirror);
        n.mulAssign(mirror);
      }).ElseIf(limb.greaterThan(.5), () => {
        // The head looks around, and towards the focus while something happens there.
        const glance = sin(t.mul(.31).add(own.mul(5))).mul(sin(t.mul(.17).add(own.mul(11)))).mul(.7);
        const nod = sin(t.mul(.23).add(own.mul(3))).mul(.07).sub(energy.mul(.12));
        const yaw = mix(glance, 0, energy).mul(follow);
        p.assign(turn(p.sub(neck), vec3(1, 0, 0), nod.mul(follow)));
        n.assign(turn(n, vec3(1, 0, 0), nod.mul(follow)));
        p.assign(turn(p, vec3(0, 1, 0), yaw).add(neck));
        n.assign(turn(n, vec3(0, 1, 0), yaw));
      });

      // Shift weight from foot to foot, or lean in a seat. Higher parts move further.
      const high = max(p.y.sub(mix(.05, .55, seated)), 0);
      p.x.addAssign(sin(t.mul(seed.mul(.5).add(.7)).add(own)).mul(high).mul(.012));
      p.z.addAssign(sin(t.mul(seed.mul(.4).add(.5)).add(own.mul(2))).mul(high).mul(.009).add(high.mul(energy).mul(.03)));
      p.y.addAssign(abs(sin(t.mul(seed.mul(2).add(6)).add(own))).mul(energy).mul(cheers).mul(seated.oneMinus()).mul(.07));

      // Colour: kinds that a game tints, then the vertex's own colour for the rest, both under the baked shade.
      const tints = attribute('tints', 'vec4'), own3 = attribute('colour', 'vec4').rgb, shade = label.w;
      const skin = unpack(tints.z); // it shows through where hair is thin, at the hairline
      const tint = select(matter.equal(SKIN), skin, select(matter.equal(HAIR), mix(unpack(tints.w), skin, label.z),
        select(matter.equal(TOP), unpack(tints.x), unpack(tints.y))));
      const fixed = matter.equal(INNER).or(matter.greaterThan(BOTTOM + .5));
      vColour.assign(select(fixed, own3, tint.mul(shade)));

      const tile = manner.w, from = rest.sub(neck), showing = label.z;
      const cell = (n, pictures, u, v) => {
        const at = vec2(mod(n, pictures.columns), floor(n.div(pictures.columns)));
        return at.add(clamp(vec2(u, v), .01, .99)).div(vec2(pictures.columns, pictures.rows));
      };
      if (faces) {
        const { size: wide, eyes, eyesDown } = FRAMES.face;
        const uv = cell(mod(tile, 64), faces, from.x.div(wide).add(.5), float(eyesDown).sub(from.y.sub(eyes).div(wide)));
        vFace.assign(vec4(uv, showing.mul(step(abs(matter.sub(SKIN)), .5)), shade));
        p.assign(select(matter.equal(FEATURE), neck, p)); // the picture brings its own eyes and mouth
      }
      if (garments) {
        const { half, top, tall } = FRAMES.garment;
        const uv = cell(floor(tile.div(64)), garments, from.x.div(half * 2).add(.5), float(top).sub(from.y).div(tall));
        vGarment.assign(vec3(uv, showing.mul(step(TOP - .5, matter))));
      }

      const spin = (v) => vec3(v.x.mul(cos(stand.w)).add(v.z.mul(sin(stand.w))), v.y,
        v.z.mul(cos(stand.w)).sub(v.x.mul(sin(stand.w))));
      vNormal.assign(cameraViewMatrix.mul(vec4(spin(n), 0)).xyz);
      return spin(p.mul(size)).add(stand.xyz);
    })();

    material.normalNode = normalize(vNormal);
    material.colorNode = Fn(() => {
      const colour = vColour.toVar();
      if (garments) { // half grey leaves the tint as it is, and the picture's alpha says where cloth is
        const cloth = texture(garments.map, vGarment.xy);
        colour.mulAssign(mix(vec3(1), cloth.rgb.mul(2), cloth.a.mul(vGarment.z)));
      }
      if (faces) {
        const face = texture(faces.map, vFace.xy);
        colour.assign(mix(colour, face.rgb.mul(vFace.w), face.a.mul(vFace.z)));
      }
      return vec4(colour, 1);
    })();
    return material;
  }

  dispose() {
    for (const { mesh } of this.slots.flat()) mesh.geometry.dispose();
    this.material.dispose();
  }
}
