/** Reading a packed crowd, and choosing who is drawn and in how much detail. No renderer is needed here. */

/**
 * The level one person shows, from its height on screen in pixels. 0 has the most detail.
 * The same rule as `greenware.crowd.select_lods`: with last frame's level as `old`, it changes only once it is past a
 * cut by the share `margin`, so somebody who hovers there does not flicker.
 */
export function chooseLevel(px, cuts, old = -1, margin = .1) {
  let level = 0;
  for (let k = 0; k < cuts.length; k++) {
    if (px < cuts[k] * (old < 0 ? 1 : k < old ? 1 + margin : 1 - margin)) level++;
  }
  return level;
}

/** Is a ball at least partly inside the view? `planes` holds six rows of nx, ny, nz, distance, facing inwards. */
export function inView(planes, x, y, z, radius) {
  for (let k = 0; k < 24; k += 4) {
    if (planes[k] * x + planes[k + 1] * y + planes[k + 2] * z + planes[k + 3] < -radius) return false;
  }
  return true;
}

/** What `examples/bystanders/pack.py` wrote: each person's joints, and the streams of its three levels. */
export function readCrowd(buffer) {
  const head = new DataView(buffer);
  if (buffer.byteLength < 28 || head.getUint32(0, true) !== 0x46546C67) throw new Error('This is not a GLB file.');
  const length = head.getUint32(12, true);
  const doc = JSON.parse(new TextDecoder().decode(new Uint8Array(buffer, 20, length)));
  const crowd = doc.extras?.crowd;
  if (!crowd) throw new Error('This GLB has no crowd in it. Make one with examples/bystanders/pack.py.');
  const start = 28 + length;
  const slice = (accessor) => {
    const view = doc.bufferViews[doc.accessors[accessor].bufferView];
    return buffer.slice(start + view.byteOffset, start + view.byteOffset + view.byteLength);
  };
  const people = crowd.people.map((person) => ({
    ...person,
    levels: person.meshes.map((mesh) => {
      const { attributes, indices } = doc.meshes[mesh].primitives[0];
      return {
        place: new Int16Array(slice(attributes.POSITION)), // x, y, z, unused
        paint: new Uint8Array(slice(attributes.NORMAL)), // normal, colour and label, four bytes each
        index: new Uint16Array(slice(indices)),
      };
    }),
  }));
  return { reach: crowd.reach, people };
}
