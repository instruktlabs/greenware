"""Versioned GLB rig binding and fixed-clock performances.

Coordinates here are glTF local TRS (metres, +Y up, +Z facing, xyzw), *after*
the Greenware authoring basis change. Source assets are never rewritten.
"""

from __future__ import annotations

from hashlib import sha256
from typing import Annotated, Literal

import numpy as np
from pydantic import BaseModel, ConfigDict, Field, JsonValue, model_validator

from greenware.bundle.clips import Clip, Track, emit, read_clips
from greenware.bundle.glb import _Bin
from greenware.bundle.read import parse_glb
from greenware.bundle.runtime import pack_glb
from greenware.record.clips import _track, check_name, check_times

Label = Annotated[str, Field(min_length=1, max_length=256, pattern=r"\S")]
Point = Annotated[list[float], Field(min_length=3, max_length=3)]
Quat = Annotated[list[float], Field(min_length=4, max_length=4)]
Factor = Annotated[float, Field(ge=0, le=1)]


class _Record(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True, allow_inf_nan=False,
                              serialize_by_alias=True, populate_by_name=True)

    def checked(self):
        """Recheck mutable tracks and nested metadata at an output boundary."""
        return type(self).model_validate(self.model_dump(by_alias=True))


class Joint(_Record):
    name: Label
    parent: Label | None
    translation: Point
    rotation: Quat


class Rig(_Record):
    version: Literal["greenware.rig/1"] = Field(alias="schema")
    asset: Label
    revision: Label
    source_sha256: Annotated[str, Field(pattern=r"^[0-9a-f]{64}$")]
    frame: Literal["glTF_m_Yup_Zfront_xyzw"]
    skin: Annotated[int, Field(ge=0)]
    rest_pose: Label
    joints: list[Joint]
    roles: dict[Label, Label]
    helpers: dict[Label, Label] = {}
    controls: list[Label] = []
    lod: Annotated[int, Field(ge=0)] = 0
    provenance: dict[Label, JsonValue] = {}

    @model_validator(mode="after")
    def hierarchy(self):
        parent = {b.name: b.parent for b in self.joints}
        if not parent or len(parent) != len(self.joints):
            raise ValueError("Need distinct named joints")
        for b in self.joints:
            if abs(np.linalg.norm(b.rotation) - 1) > 2e-5:
                raise ValueError("Non-unit rest orientation")
            seen, key = set(), b.name
            while key is not None:
                if key in seen or key not in parent:
                    raise ValueError("Cyclic or missing parent")
                seen.add(key)
                key = parent[key]
        roots = [k for k, p in parent.items() if p is None]
        if len(roots) != 1 or self.roles.get("root") != roots[0]:
            raise ValueError("Map root to the single root joint")
        if set(self.roles) & set(self.helpers):
            raise ValueError("Role also assigned as a helper")
        links = list(self.roles.values()) + list(self.helpers.values())
        if set(links) - parent.keys() or len(links) != len(set(links)):
            raise ValueError("Map roles and helpers to distinct existing joints")
        if len(set(self.controls)) != len(self.controls):
            raise ValueError("Repeated control name")
        return self


def _joints(doc, skin):
    if type(skin) is not int or not 0 <= skin < len(doc.get("skins", [])):
        raise ValueError("Choose a skin by zero-based index")
    nodes = doc["nodes"]
    joint_ids = doc["skins"][skin]["joints"]
    if not joint_ids or any(type(i) is not int or not 0 <= i < len(nodes) for i in joint_ids):
        raise ValueError("Invalid skin joint indices")
    parent = {}
    for i, node in enumerate(nodes):
        for child in node.get("children", []):
            if type(child) is not int or not 0 <= child < len(nodes) or child in parent:
                raise ValueError("Expected a tree of nodes")
            parent[child] = i
    group = set(joint_ids)
    bones = []
    for i in joint_ids:
        node, up = nodes[i], parent.get(i)
        if "matrix" in node or node.get("scale", [1, 1, 1]) != [1, 1, 1]:
            raise ValueError("Bake scales and matrices to unit-scale TRS before binding")
        if up not in group:
            # An identity wrapper above the entire rig is fine. Do not silently
            # collapse a scaled parent or an animated non-joint between bones.
            seen = set()
            while up is not None:
                if up in seen or up in group:
                    raise ValueError("Ancestor loop or non-joint between joints")
                seen.add(up)
                obj = nodes[up]
                if ("matrix" in obj or obj.get("scale", [1]*3) != [1]*3
                        or obj.get("rotation", [0, 0, 0, 1]) != [0, 0, 0, 1]
                        or obj.get("translation", [0]*3) != [0]*3):
                    raise ValueError("The outer rig transform must be identity")
                up = parent.get(up)
        bones.append(Joint(name=node.get("name"), parent=None if up is None else nodes[up]["name"],
                           translation=node.get("translation", [0., 0., 0.]),
                           rotation=node.get("rotation", [0., 0., 0., 1.])))
    return bones, joint_ids


def bind_rig(source: bytes, *, asset, revision, rest_pose, roles, skin=0, **metadata) -> Rig:
    """Describe the exact exported rig, with project-chosen semantic roles."""
    doc, _ = parse_glb(source)
    joints, _ = _joints(doc, skin)
    return Rig(schema="greenware.rig/1", asset=asset, revision=revision, skin=skin,
               frame="glTF_m_Yup_Zfront_xyzw", source_sha256=sha256(source).hexdigest(),
               rest_pose=rest_pose, roles=roles, joints=joints, **metadata)


class Event(_Record):
    tick: Annotated[int, Field(ge=0)]
    kind: Label
    target: Label | None = None
    data: dict[Label, JsonValue] = {}


def _speed(points, hz):
    return np.gradient(np.asarray(points, float), axis=0) * hz


class Performance(_Record):
    version: Literal["greenware.motion/1"] = Field(alias="schema")
    name: Label
    rig: Rig
    hz: Annotated[int, Field(ge=1, le=1000)]
    rotations: dict[Label, list[Quat]]
    translations: dict[Label, list[Point]]
    center: Annotated[list[Point], Field(min_length=2)]
    velocity: list[Point]
    contacts: dict[Label, list[Factor]] = {}
    phase: list[Factor | None] | None = None
    events: list[Event] = []
    controls: dict[Label, list[float]] = {}
    retarget: dict[Label, JsonValue] = {}

    @property
    def times(self):
        return np.arange(len(self.center), dtype=float) / self.hz

    @model_validator(mode="after")
    def clock(self):
        check_name(self.name, set())
        check_times(self.times.astype("<f4"))
        n = len(self.center)
        joints = {b.name for b in self.rig.joints}
        root = self.rig.roles["root"]
        for tracks in (self.translations, self.rotations):
            if root not in tracks or set(tracks) - joints:
                raise ValueError("Need both root tracks and only bound joints")
        for tracks in (self.translations, self.rotations, self.controls, self.contacts):
            if any(len(values) != n for values in tracks.values()):
                raise ValueError("One value per clock tick is required")
        if set(self.controls) - set(self.rig.controls):
            raise ValueError("Unknown animation control")
        if self.phase is not None and len(self.phase) != n:
            raise ValueError("Expected one phase or null per tick")
        for q in self.rotations.values():
            arr = np.asarray(q)
            if not np.allclose(np.linalg.norm(arr, axis=1), 1., atol=2e-6, rtol=0):
                raise ValueError("Rotations must be unit xyzw quaternions")
            if np.any((arr[1:] * arr[:-1]).sum(1) < -1.e-7):
                raise ValueError("Discontinuous quaternion signs")
        if any(np.abs(v).max() > np.finfo(np.float32).max for v in self.translations.values()):
            raise ValueError("Translations exceed glTF precision range")
        if len(self.velocity) != n or not np.allclose(self.velocity, _speed(self.center, self.hz),
                                                     rtol=1e-6, atol=1e-7):
            raise ValueError("Velocity must agree with the center trajectory")
        ticks = [e.tick for e in self.events]
        if ticks != sorted(ticks) or any(i >= n for i in ticks):
            raise ValueError("Events must be ordered on the motion clock")
        return self

    def at(self, tick: int):
        """Sample a single exact tick, including simultaneous events in input order."""
        if type(tick) is not int or not 0 <= tick < len(self.center):
            raise ValueError("Tick outside the performance")
        return dict(rotations={k: v[tick] for k, v in self.rotations.items()},
                    translations={k: v[tick] for k, v in self.translations.items()},
                    center=self.center[tick], velocity=self.velocity[tick],
                    contacts={k: v[tick] for k, v in self.contacts.items()},
                    controls={k: v[tick] for k, v in self.controls.items()},
                    phase=self.phase[tick] if self.phase is not None else None,
                    events=[e.model_dump() for e in self.events if e.tick == tick])


def performance(rig: Rig, name, *, hz=60, rotations, translations, center, **annotations) -> Performance:
    """Build a JSON-portable take from absolute local TRS tracks on the GLB rig."""
    points = np.asarray(center)
    if points.dtype.kind not in "fiu" or points.ndim != 2 or points.shape[1] != 3 or len(points) < 2:
        raise ValueError("Expected at least two center positions in world metres")
    if type(hz) is not int or hz < 1:
        raise ValueError("Invalid sample rate")
    def tracks(values, width):
        return {key: _track(data, key, width, len(points)).tolist() for key, data in values.items()}
    return Performance(schema="greenware.motion/1", rig=rig.checked(), name=name, hz=hz,
                       translations=tracks(translations, 3), rotations=tracks(rotations, 4),
                       center=points.tolist(), velocity=_speed(points, hz).tolist(), **annotations)


def animated_glb(source: bytes, motion: Performance) -> bytes:
    """Append standard animation channels and versioned extras to a separate derivative."""
    motion = motion.checked()
    doc, binary = parse_glb(source)
    rig = motion.rig
    joints, nodes = _joints(doc, rig.skin)
    if sha256(source).hexdigest() != rig.source_sha256 or joints != rig.joints:
        raise ValueError("Rig or source revision changed")
    check_name(motion.name, {a.get("name", "").casefold() for a in doc.get("animations", [])})
    size = doc["buffers"][0]["byteLength"]
    if not 0 <= size <= len(binary) or len(binary) - size > 3:
        raise ValueError("Inconsistent embedded buffer length")
    # Use the existing Greenware animation writer. Preserve all original
    # indices and bufferViews, including quantized and meshopt primitives.
    b = _Bin()
    b.data = bytearray(binary)
    b.views = doc.setdefault("bufferViews", [])
    b.accessors = doc.setdefault("accessors", [])
    tracks = [Track(i, path, np.asarray(values[bone.name], dtype="<f4"))
              for i, bone in enumerate(joints)
              for path, values in (("rotation", motion.rotations), ("translation", motion.translations))
              if bone.name in values]
    clip = Clip(motion.name, motion.times.astype("<f4"), tracks)
    anim = emit(clip, nodes, b)
    anim["extras"] = {"greenware": motion.model_dump(exclude={"rotations", "translations"})}
    doc.setdefault("animations", []).append(anim)
    doc["buffers"][0]["byteLength"] = len(b.data)
    return pack_glb(doc, bytes(b.data))


def read_performance(data: bytes, name: str) -> Performance:
    """Read a performance made by animated_glb and verify the embedded clock and hierarchy."""
    doc, binary = parse_glb(data)
    found = [a for a in doc.get("animations", []) if a.get("name") == name]
    if len(found) != 1:
        raise ValueError("Choose a unique animation name")
    details = found[0].get("extras", {}).get("greenware", {})
    if not isinstance(details, dict) or details.get("name") != name or details.get("schema") != "greenware.motion/1":
        raise ValueError("Missing Greenware motion metadata")
    rig = Rig.model_validate(details.get("rig"))
    bones, nodes = _joints(doc, rig.skin)
    if bones != rig.joints:
        raise ValueError("Mismatched rig bind pose")
    part, = read_clips({**doc, "animations": found}, binary, nodes,
                       skip_sweep=False, controls=details.get("controls", {}))
    kwargs = {}
    for key in ("rotation", "translation"):
        kwargs[key+"s"] = {bones[t.joint].name: t.values.tolist() for t in part.tracks if t.path == key}
    take = Performance.model_validate({**details, **kwargs})
    if not np.array_equal(take.times.astype("<f4"), part.times):
        raise ValueError("Animation keys differ from the annotated clock")
    return take
