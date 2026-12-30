"""Named performances in emitted skeleton-local glTF coordinates.

The author rotates about a rest-space pivot. Changes of basis happen
once here, never in individual game adapters. Track indices refer to
skin.joints, not to nodes. One clock is shared across all the tracks.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from greenware.bundle.frame import TO_GLTF
from greenware.bundle.storage import bad_bundle
from greenware.record.clips import check_name, check_times, read_samples


@dataclass(eq=False)
class Track:
    joint: int
    path: str
    values: np.ndarray


@dataclass(eq=False)
class Clip:
    name: str
    times: np.ndarray
    tracks: list[Track]

    def describe(self, bones):
        return {"name": self.name, "duration_s": float(self.times[-1]), "keys": len(self.times),
                "interpolation": "LINEAR",
                "rotations": [bones[t.joint].name for t in self.tracks if t.path == "rotation"],
                "translations": [bones[t.joint].name for t in self.tracks if t.path == "translation"]}

    def same(self, other):
        return (self.name == other.name and np.array_equal(self.times, other.times)
                and len(self.tracks) == len(other.tracks)
                and all(a.joint == b.joint and a.path == b.path and np.array_equal(a.values, b.values)
                        for a, b in zip(self.tracks, other.tracks)))


def _turn(rotation, basis, rest):
    # q_local = (q_delta expressed in the parent's glTF bind axes) * q_rest.
    v = rotation[:, :3] @ basis.T
    w = rotation[:, 3:]
    xyz = w * rest[:3] + rest[3] * v + np.cross(v, rest[:3])
    q = np.column_stack((xyz, w[:, 0] * rest[3] - v @ rest[:3]))
    q /= np.linalg.norm(q, axis=1, keepdims=True)
    if (q[1:] * q[:-1]).sum(1).min() < 0:
        signs = np.where((q[1:] * q[:-1]).sum(1) < 0, -1., 1.)
        q[1:] *= np.cumprod(signs)[:, None]
    return q.astype("<f4")


def performances(record, skin, binary):
    """Convert the program frame to each parent frame and apply the local rest transform."""
    from greenware.draw.bones import bone_frames

    frames = bone_frames(record)
    index = {node.name: i for i, node in enumerate(skin.bones)}
    basis = {node.name: TO_GLTF @ frames[node.parent][:3, :3].T if node.parent else TO_GLTF
             for node in skin.bones}
    out = []
    for clip in record.clips:
        times, rotations, shifts = read_samples(clip, binary)
        tracks = []
        for i, key in enumerate(clip.rotations):
            j = index[key]
            values = _turn(rotations[:, i], basis[key], np.asarray(skin.bones[j].rotation))
            tracks.append(Track(j, "rotation", values))
        for i, key in enumerate(clip.translations):
            j = index[key]
            moved = shifts[:, i] @ basis[key].T + skin.bones[j].translation
            if not np.isfinite(moved).all() or (np.abs(moved) > np.finfo(np.float32).max).any():
                raise ValueError(f"clip {clip.name} moves {key} beyond a finite glTF translation")
            tracks.append(Track(j, "translation", moved.astype("<f4")))
        out.append(Clip(clip.name, times.copy(), tracks))
    return out


def emit(clip, joints, binary):
    clock = binary.add(clip.times[:, None], "SCALAR", 5126, None, minmax=True)
    samplers, channels = [], []
    for i, track in enumerate(clip.tracks):
        output = binary.add(track.values, "VEC4" if track.path == "rotation" else "VEC3", 5126, None)
        samplers.append({"input": clock, "interpolation": "LINEAR", "output": output})
        channels.append({"sampler": i, "target": {"node": joints[track.joint], "path": track.path}})
    return {"name": clip.name, "samplers": samplers, "channels": channels}


def read_clips(doc, binary, joints, *, skip_sweep=True, controls=None):
    """Read only the supported Greenware format. A bad track must never silently become a rest key."""
    from greenware.bundle.read import accessor

    joint_by_node = {node: i for i, node in enumerate(joints)}

    def index(i, table):
        if type(i) is not int or i < 0 or i >= len(table):
            raise ValueError("invalid sampler or accessor index")
        return table[i]

    def samples(i, kind):
        acc = index(i, doc["accessors"])
        if (acc["componentType"] != 5126 or acc["type"] != kind or "sparse" in acc
                or acc.get("normalized", False) is not False):
            raise ValueError(f"expected float {kind} values")
        # Like the writer, use one complete, tightly packed view per accessor.
        # The ordinary and meshopt paths both reach here after buffer expansion.
        view = index(acc["bufferView"], doc["bufferViews"])
        count, length = acc["count"], view["byteLength"]
        offset, start = acc.get("byteOffset", 0), view.get("byteOffset", 0)
        size = doc["buffers"][0]["byteLength"]
        stride = {"SCALAR": 4, "VEC3": 12, "VEC4": 16}[kind]
        if (any(type(n) is not int for n in (count, length, offset, start, size, view["buffer"]))
                or count < 2 or view["buffer"] != 0 or offset != 0 or start < 0 or start % 4
                or length != stride * count or "byteStride" in view
                or start + length > size or size > len(binary)):
            raise ValueError("invalid motion sample count or buffer range")
        return accessor(doc, binary, i)

    out = []
    existing = set()
    try:
        for anim in doc.get("animations", [])[1 if skip_sweep else 0:]:
            name = anim["name"]
            check_name(name, existing)
            existing.add(name.casefold())
            channels, samplers = anim["channels"], anim["samplers"]
            if not channels or len(channels) != len(samplers):
                raise ValueError("each track needs a sampler")
            clock = samplers[0]["input"]
            times = samples(clock, "SCALAR").reshape(-1)
            check_times(times)
            tracks, used = [], set()
            for ch in channels:
                target = ch["target"]
                sampler = index(ch["sampler"], samplers)
                path, node = target["path"], target["node"]
                if path == "weights" and controls is not None:
                    # A portable performance can mirror declared scalar
                    # controls into standard glTF morph weights. Require
                    # exact agreement at file precision on the same clock.
                    owner = index(node, doc["nodes"])
                    mesh = index(owner["mesh"], doc["meshes"])
                    names = mesh["extras"]["targetNames"]
                    if ((node, path) in used or not isinstance(names, list) or not names
                            or any(not isinstance(k, str) or k not in controls for k in names)
                            or len(set(names)) != len(names) or not mesh["primitives"]
                            or any(len(p["targets"]) != len(names) for p in mesh["primitives"])):
                        raise ValueError("invalid morph names, node or undeclared control")
                    if (sampler.get("interpolation", "LINEAR") != "LINEAR"
                            or type(sampler["input"]) is not int or sampler["input"] != clock):
                        raise ValueError("morph controls must share the performance clock")
                    weights = samples(sampler["output"], "SCALAR").reshape(-1)
                    if len(weights) != len(times)*len(names) or not np.isfinite(weights).all():
                        raise ValueError("invalid morph weight count or value")
                    for j, name_key in enumerate(names):
                        values = np.asarray(controls[name_key], dtype="<f4")
                        if not np.array_equal(values, weights[j::len(names)]):
                            raise ValueError("morph weights disagree with declared controls")
                    used.add((node, path))
                    continue
                if (path not in ("rotation", "translation") or type(node) is not int
                        or node not in joint_by_node or (node, path) in used):
                    raise ValueError("expected distinct rotation or translation tracks on bones")
                used.add((node, path))
                if (sampler.get("interpolation", "LINEAR") != "LINEAR"
                        or type(sampler["input"]) is not int or sampler["input"] != clock):
                    raise ValueError("tracks must share one clock and use LINEAR interpolation")
                values = samples(sampler["output"], "VEC4" if path == "rotation" else "VEC3")
                if len(values) != len(times) or not np.isfinite(values).all():
                    raise ValueError("expected one finite sample per key")
                if path == "rotation" and not np.allclose(np.linalg.norm(values, axis=1), 1., rtol=0., atol=2e-6):
                    raise ValueError("expected unit quaternions")
                tracks.append(Track(joint_by_node[node], path, values))
            out.append(Clip(name, times, tracks))
    except (ValueError, TypeError, IndexError, KeyError, AttributeError, OverflowError, FloatingPointError) as exc:
        raise bad_bundle(f"invalid authored motion clip: {exc}") from None
    return out
