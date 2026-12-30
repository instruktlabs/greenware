// Only Greenware supplies these modules, from a digest-checked local archive.
// Positions and attributes are tightly packed little-endian float32 arrays.
import { readFileSync } from 'node:fs';
import { createHash } from 'node:crypto';
const request = JSON.parse(readFileSync(0, 'utf8'));
const hashes = {
    encoder: '1838ec71953c9008ad2eb06bb2ab34c588e3403ed7db2206420b72dcdef208cd',
    decoder: 'd428e73a000057c6c94bfcedc3412d0c2dc14ca8800e88553aab05113ad2bf19',
    simplifier: 'd2e80c60a84c700947f97ab4678cc222a5b9ab409a0745eef2dcaa79bb1ef922',
};
const load = key => {
    const bytes = Buffer.from(request.modules[key], 'base64');
    if (createHash('sha256').update(bytes).digest('hex') !== hashes[key]) throw Error('unverified module');
    return import('data:text/javascript;base64,' + bytes.toString('base64'));
};
const encoder = request.modules.encoder && (await load('encoder')).MeshoptEncoder;
const reducer = request.modules.simplifier && (await load('simplifier')).MeshoptSimplifier;
const decoder = request.modules.decoder && (await load('decoder')).MeshoptDecoder;
await Promise.all([encoder?.ready, reducer?.ready, decoder?.ready]);

const read = (type, bytes) => new type(Uint8Array.from(Buffer.from(bytes, 'base64')).buffer);
const pack = a => Buffer.from(a.buffer, a.byteOffset, a.byteLength).toString('base64');
const results = [];
for (const item of request.jobs) {
    if (decoder) {
        const {count, stride, mode} = item;
        const bytes = read(Uint8Array, item.bytes);
        const decoded = new Uint8Array(count * stride);
        if (encoder) {
            // A triangle codec can rotate the corners. Use a sequence unless the
            // triangle codec reproduces every index in exactly the input order.
            let encoded = encoder.encodeGltfBuffer(bytes, count, stride, mode);
            let chosen = mode;
            if (mode === 'INDICES' && count % 3 === 0) {
                const tri = encoder.encodeGltfBuffer(bytes, count, stride, 'TRIANGLES');
                if (tri.length < encoded.length) {
                    decoder.decodeGltfBuffer(decoded, count, stride, tri, 'TRIANGLES');
                    if (!Buffer.compare(bytes, decoded)) {
                        encoded = tri;
                        chosen = 'TRIANGLES';
                    }
                }
            }
            decoder.decodeGltfBuffer(decoded, count, stride, encoded, chosen);
            if (Buffer.compare(bytes, decoded)) throw Error('changed accessor');
            results.push({mode: chosen, bytes: pack(encoded)});
        } else {
            decoder.decodeGltfBuffer(decoded, count, stride, bytes, mode, item.filter);
            results.push({bytes: pack(decoded)});
        }
        continue;
    }
    let indices = read(Uint32Array, item.indices);
    let error = 0;
    if (indices.length > item.target) {
        [indices, error] = reducer.simplifyWithAttributes(
            indices, read(Float32Array, item.points), 3, read(Float32Array, item.attrs),
            item.weights.length, item.weights, null, item.target, item.limit, ['LockBorder']
        );
    }
    if (!indices.length) throw Error('empty geometry');
    // Keep the pre-order triangles too, to measure the order at a fixed geometry.
    const before = pack(indices);
    const [mapping, count] = encoder.reorderMesh(indices, true, false);
    const old = new Uint32Array(count);
    mapping.forEach((slot, i) => { if (slot < count) old[slot] = i; });
    results.push({ before, order: pack(indices.map(id => old[id])), error });
}
process.stdout.write(JSON.stringify(results));
