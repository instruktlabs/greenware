"""A performance for a rig that already sits in a GLB: absolute joint tracks, contacts and events on one fixed clock.

`asset.clip` takes turns and shifts from the rest pose, in the program's frame. Everything here is the exported
file's own: glTF node transforms relative to the parent joint, in metres, +Y up, +Z forward, xyzw quaternions. The
source file is read, never changed.
"""
from __future__ import annotations

from collections.abc import Mapping
from hashlib import sha256
from typing import Annotated, Any, Literal

import numpy as np
from pydantic import BaseModel, ConfigDict, Field, JsonValue, model_validator

from greenware._arrays import reals, whole
from greenware.bundle.clips import Clip, Track, emit, read_clips
from greenware.bundle.glb import _Bin
from greenware.bundle.read import accessor, parse_glb
from greenware.bundle.runtime import pack_glb
from greenware.errors import Fault, GreenwareError
from greenware.record.clips import _track, check_name, check_times

__all__ = ["Event", "Joint", "Performance", "Rig", "animated_glb", "bind_rig", "performance", "read_performance"]

Label = Annotated[str, Field(min_length=1, max_length=256, pattern=r"\S")]
Point = Annotated[list[float], Field(min_length=3, max_length=3)]
Quat = Annotated[list[float], Field(min_length=4, max_length=4)]
Share = Annotated[float, Field(ge=0, le=1)]


class _Record(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True, allow_inf_nan=False, serialize_by_alias=True)

    def checked(self):
        """This record validated again. Its lists can have been edited since it was made."""
        return type(self).model_validate(self.model_dump())


class Joint(_Record):
    """One joint's rest transform, relative to its parent joint."""

    name: Label
    parent: Label | None
    translation: Point
    rotation: Quat


class Rig(_Record):
    """The skeleton of one exact GLB (`source_sha256`), its joints in the skin's own order."""

    version: Literal["greenware.rig/1"] = Field(alias="schema")
    asset: Label
    revision: Label
    source_sha256: Annotated[str, Field(pattern=r"^[0-9a-f]{64}$")]
    frame: Literal["glTF_m_Yup_Zfront_xyzw"]
    skin: Annotated[int, Field(ge=0)]
    rest_pose: Label
    joints: list[Joint]
    roles: dict[Label, Label]
    controls: list[Label] = []

    @model_validator(mode="after")
    def _one_tree(self):
        parents = {joint.name: joint.parent for joint in self.joints}
        if len(parents) != len(self.joints):
            names = [joint.name for joint in self.joints]
            raise ValueError(f"two joints are named {next(n for n in names if names.count(n) > 1)!r}: "
                             "give each joint its own name")
        for joint in self.joints:
            if abs(np.linalg.norm(joint.rotation) - 1) > 2e-5:
                raise ValueError(f"joint {joint.name!r} needs a unit xyzw rest rotation")
            seen, name = set(), joint.name
            while name is not None:
                if name in seen or name not in parents:
                    raise ValueError(f"joint {joint.name!r} does not lead up to a root through joints of this rig")
                seen.add(name)
                name = parents[name]
        roots = [name for name, parent in parents.items() if parent is None]
        if len(roots) != 1:
            raise ValueError(f"a rig has one root joint, and this one has {len(roots)}: "
                             f"{', '.join(roots[:4]) or 'none'}")
        if self.roles.get("root") != roots[0]:
            raise ValueError(f"the root role belongs to {roots[0]!r}, the joint without a parent")
        for role, name in self.roles.items():
            if name not in parents:
                raise ValueError(f"role {role!r} names {name!r}, which is not a joint of this rig")
        if len(set(self.roles.values())) != len(self.roles):
            raise ValueError("two roles name the same joint: give each role its own")
        if len(set(self.controls)) != len(self.controls):
            raise ValueError("a control is listed twice")
        return self


class Event(_Record):
    """Something that happens on one tick, such as a foot landing."""

    tick: Annotated[int, Field(ge=0)]
    kind: Label
    target: Label | None = None
    data: dict[Label, JsonValue] = {}


class Performance(_Record):
    """A take on `rig`: one value per tick in every track, from tick 0, at `hz` ticks a second."""

    version: Literal["greenware.motion/1"] = Field(alias="schema")
    name: Label
    rig: Rig
    hz: Annotated[int, Field(ge=1, le=1000)]
    rotations: dict[Label, list[Quat]]
    translations: dict[Label, list[Point]]
    center: Annotated[list[Point], Field(min_length=2)]
    contacts: dict[Label, list[Share]] = {}
    phase: list[Share | None] | None = None
    events: list[Event] = []
    controls: dict[Label, list[float]] = {}
    notes: dict[Label, JsonValue] = {}

    @property
    def times(self) -> np.ndarray:
        """Seconds at each tick."""
        return np.arange(len(self.center)) / self.hz

    @property
    def velocity(self) -> np.ndarray:
        """The center's speed at each tick in metres a second: centred differences, one-sided at the two ends."""
        return np.gradient(np.asarray(self.center, dtype=float), axis=0) * self.hz

    @model_validator(mode="after")
    def _one_clock(self):
        check_name(self.name, set())
        check_times(self.times.astype("<f4"))
        joints = {joint.name for joint in self.rig.joints}
        root = self.rig.roles["root"]
        for kind, tracks in (("rotation", self.rotations), ("translation", self.translations)):
            if root not in tracks:
                raise ValueError(f"the root joint {root!r} needs a {kind} track")
            if unknown := sorted(set(tracks) - joints):
                raise ValueError(f"the {kind} track {unknown[0]!r} is not a joint of this rig")
        if unknown := sorted(set(self.controls) - set(self.rig.controls)):
            raise ValueError(f"control {unknown[0]!r} is not declared by the rig: list it in bind_rig(controls=...)")
        lanes = {f"{kind} {name!r}": track for kind, tracks in (
            ("rotation", self.rotations), ("translation", self.translations), ("contact", self.contacts),
            ("control", self.controls)) for name, track in tracks.items()}
        if self.phase is not None:
            lanes["phase"] = self.phase
        n = len(self.center)
        for label, track in lanes.items():
            if len(track) != n:
                raise ValueError(f"{label} has {len(track)} values and center has {n}: give one per tick")
        for name, track in self.rotations.items():
            turns = np.asarray(track)
            if not np.allclose(np.linalg.norm(turns, axis=1), 1., atol=2e-6, rtol=0):
                raise ValueError(f"rotation {name!r} needs unit xyzw quaternions")
            flips = np.flatnonzero((turns[1:] * turns[:-1]).sum(axis=1) < -1e-7)
            if len(flips):
                raise ValueError(f"rotation {name!r} changes sign between ticks {flips[0]} and {flips[0] + 1}: q and "
                                 "-q are one turn, so negate the later ones or a player spins the long way round")
        for name, track in self.translations.items():
            if np.abs(track).max() > np.finfo(np.float32).max:
                raise ValueError(f"translation {name!r} does not fit in 32-bit metres")
        ticks = [event.tick for event in self.events]
        if ticks != sorted(ticks):
            raise ValueError("list the events in the order of their ticks")
        if ticks and ticks[-1] >= n:
            raise ValueError(f"an event on tick {ticks[-1]} is past the last tick, {n - 1}")
        return self

    def at(self, tick: int) -> dict[str, Any]:
        """Everything on one tick. Events of the same tick keep the order they were listed in."""
        tick = whole(tick, "tick", 0)
        if tick >= len(self.center):
            raise ValueError(f"tick {tick} is past the last tick, {len(self.center) - 1}")
        return {"rotations": {k: v[tick] for k, v in self.rotations.items()},
                "translations": {k: v[tick] for k, v in self.translations.items()},
                "center": self.center[tick], "velocity": self.velocity[tick].tolist(),
                "contacts": {k: v[tick] for k, v in self.contacts.items()},
                "controls": {k: v[tick] for k, v in self.controls.items()},
                "phase": None if self.phase is None else self.phase[tick],
                "events": [event.model_dump() for event in self.events if event.tick == tick]}


_BAKE = "Bake the transform into the mesh and the joints' positions in the source, then export it again."


def _still(node, *, scale_only: bool = False) -> bool:
    """Whether a node's transform is the identity, or for `scale_only` whether it has no scale."""
    rest: dict[str, list[int]] = {"scale": [1, 1, 1]}
    if not scale_only:
        rest |= {"rotation": [0, 0, 0, 1], "translation": [0, 0, 0]}
    return "matrix" not in node and all(np.allclose(node.get(k, v), v, rtol=0, atol=1e-6) for k, v in rest.items())


def _joints(doc, skin) -> tuple[list[Joint], list[int]]:
    """The skin's joints in its own order, and their node numbers."""
    skins, nodes = doc.get("skins", []), doc.get("nodes", [])
    if whole(skin, "skin", 0) >= len(skins):
        raise Fault(f"the GLB has {len(skins)} skins and no skin {skin}", "Export the rig with its mesh as one skinned "
                    "GLB, and give the skin's number, from 0.")
    ids = skins[skin]["joints"]
    if not ids or any(type(i) is not int or not 0 <= i < len(nodes) for i in ids):
        raise Fault("the skin lists a joint the GLB does not have", "Export the source again.")
    parent: dict[int, int] = {}
    for i, node in enumerate(nodes):
        for child in node.get("children", []):
            if child in parent:
                raise Fault(f"node {child} has two parents", "Export the source again.")
            parent[child] = i
    found, group = [], set(ids)
    for i in ids:
        node, up = nodes[i], parent.get(i)
        name = node.get("name")
        if not isinstance(name, str) or not name.strip():
            raise Fault(f"joint node {i} has no name", "Name every joint in the source, then export it again.")
        if not _still(node, scale_only=True):
            raise Fault(f"joint {name!r} is scaled or holds a matrix", _BAKE)
        if up not in group:
            # Only a still container may sit above the whole rig. Anything else would be left out of the joint's
            # own transform without a word.
            seen = set()
            while up is not None:
                if up in group:
                    raise Fault(f"a node that is not a joint sits between {name!r} and its parent joint",
                                "Add that node to the skin or remove it in the source, then export it again.")
                if up in seen:
                    raise Fault(f"the nodes above joint {name!r} form a loop", "Export the source again.")
                if not _still(nodes[up]):
                    raise Fault(f"{nodes[up].get('name', f'node {up}')!r} moves the whole rig", _BAKE)
                seen.add(up)
                up = parent.get(up)
        found.append(Joint(name=name, parent=None if up is None else nodes[up]["name"],
                           translation=node.get("translation", [0., 0., 0.]),
                           rotation=node.get("rotation", [0., 0., 0., 1.])))
    return found, ids


def _same_rest(a: list[Joint], b: list[Joint]) -> bool:
    return ([(j.name, j.parent) for j in a] == [(j.name, j.parent) for j in b]
            and all(np.allclose([*j.translation, *j.rotation], [*k.translation, *k.rotation], rtol=0, atol=1e-6)
                    for j, k in zip(a, b)))


def bind_rig(source: bytes, *, asset: str, revision: str, rest_pose: str, roles: Mapping[str, str] | None = None,
             controls=(), skin: int = 0) -> Rig:
    """Describe the skeleton in these exact GLB bytes, so a performance made for it cannot land on another.

    `roles` gives your own names to joints, such as {"left_foot": "foot_L"}; the root is filled in. `controls`
    declares the scalar tracks a performance may carry beside the joints.
    """
    doc, _ = parse_glb(source)
    joints, _ = _joints(doc, skin)
    root = {"root": joint.name for joint in joints if joint.parent is None}
    return Rig(schema="greenware.rig/1", asset=asset, revision=revision, source_sha256=sha256(source).hexdigest(),
               frame="glTF_m_Yup_Zfront_xyzw", skin=skin, rest_pose=rest_pose, joints=joints,
               roles={**root, **(roles or {})}, controls=list(controls))


def performance(rig: Rig, name: str, *, hz: int = 60, rotations, translations, center, contacts=None, phase=None,
                events=(), controls=None, notes=None) -> Performance:
    """Make a take from tracks sampled `hz` times a second, starting at zero.

    `rotations` and `translations` map joint names to xyzw quaternions and metres relative to the parent joint.
    They replace the rest transform, and the root needs both. Quaternions are normalized and their signs made
    continuous. `center` is the world position of the body's center in metres.
    """
    points = reals(center, "center", (None, 3))

    def tracks(given, label, width):
        if not isinstance(given, Mapping):
            raise ValueError(f"{label} must map joint names to samples, such as {{'hips': [...]}}")
        return {key: _track(values, key, width, len(points)).tolist() for key, values in given.items()}

    def lanes(given, label):
        return {key: reals(values, f"{label} {key!r}", (None,)).tolist() for key, values in (given or {}).items()}

    return Performance(schema="greenware.motion/1", name=name, rig=rig.checked(), hz=hz,
                       rotations=tracks(rotations, "rotations", 4),
                       translations=tracks(translations, "translations", 3),
                       center=points.tolist(), contacts=lanes(contacts, "contact"), phase=phase, events=list(events),
                       controls=lanes(controls, "control"), notes=notes or {})


def animated_glb(source: bytes, motion: Performance) -> bytes:
    """A copy of the source GLB with the take added as a glTF animation. Everything already in it stays as it was.

    The rest of the performance travels in the animation's `extras`, where read_performance finds it.
    """
    motion = motion.checked()
    doc, binary = parse_glb(source)
    joints, nodes = _joints(doc, motion.rig.skin)
    if sha256(source).hexdigest() != motion.rig.source_sha256 or not _same_rest(joints, motion.rig.joints):
        raise Fault("this GLB is not the one the performance was made for",
                    "Bind the rig again with bind_rig, check the take on the changed asset, then make the performance.")
    check_name(motion.name, {(clip.get("name") or "").casefold() for clip in doc.get("animations", [])})
    buffers = doc.setdefault("buffers", [{"byteLength": 0}])  # a rig without a mesh can have none
    if not 0 <= len(binary) - buffers[0]["byteLength"] <= 3:
        raise Fault("the GLB's buffer is not the length it says", "Export the source again.")
    # New data goes after the old, so every view and accessor the source has keeps its number and its bytes.
    out = _Bin()
    out.data = bytearray(binary)
    out.views = doc.setdefault("bufferViews", [])
    out.accessors = doc.setdefault("accessors", [])
    tracks = [Track(i, path, np.asarray(values[joint.name], dtype="<f4")) for i, joint in enumerate(joints)
              for path, values in (("rotation", motion.rotations), ("translation", motion.translations))
              if joint.name in values]
    clip = emit(Clip(motion.name, motion.times.astype("<f4"), tracks), nodes, out)
    clip["extras"] = {"greenware": motion.model_dump(exclude={"rotations", "translations"})}
    doc.setdefault("animations", []).append(clip)
    buffers[0]["byteLength"] = len(out.data)
    return pack_glb(doc, bytes(out.data))


_REWRITE = "Write the performance into the source GLB again with animated_glb, or read its saved JSON."


def _apart(clip) -> tuple[dict, list[tuple[int, dict]]]:
    """The clip without its shape weights (motion/morphs.py), and each of those: its node and its sampler."""
    shaped = [c for c in clip["channels"] if c["target"]["path"] == "weights"]
    if not shaped:
        return clip, []
    gone = {c["sampler"] for c in shaped}
    kept = [i for i in range(len(clip["samplers"])) if i not in gone]
    bones = [{**c, "sampler": kept.index(c["sampler"])} for c in clip["channels"] if c not in shaped]
    return ({**clip, "samplers": [clip["samplers"][i] for i in kept], "channels": bones},
            [(c["target"]["node"], clip["samplers"][c["sampler"]]) for c in shaped])


def read_performance(data: bytes, name: str) -> Performance:
    """The performance `name` from a GLB that animated_glb wrote, checked against the file's own joints and keys."""
    doc, binary = parse_glb(data)
    clips = [clip for clip in doc.get("animations", []) if clip.get("name") == name]
    if len(clips) != 1:
        held = ", ".join(str(clip.get("name")) for clip in doc.get("animations", [])) or "none"
        raise Fault(f"the GLB has {len(clips)} animations named {name!r}", f"Give the name of one it holds: {held}.")
    extras = clips[0].get("extras")
    details = extras.get("greenware") if isinstance(extras, dict) else None
    if not isinstance(details, dict) or details.get("schema") != "greenware.motion/1" or details.get("name") != name:
        raise Fault(f"animation {name!r} carries no greenware.motion/1 record",
                    "Some tools drop glTF extras when they save. " + _REWRITE)
    rig = Rig.model_validate(details.get("rig"))
    joints, nodes = _joints(doc, rig.skin)
    if not _same_rest(joints, rig.joints):
        raise Fault(f"the GLB's rest pose is not the one {name!r} was made on", _REWRITE)
    bones, shaped = _apart(clips[0])
    try:
        clip, = read_clips(doc, binary, nodes, [bones])
    except GreenwareError as exc:
        raise Fault(f"the keys of {name!r} are not as animated_glb writes them: {exc.message}", _REWRITE) from None
    tracks = {f"{path}s": {joints[t.joint].name: t.values.tolist() for t in clip.tracks if t.path == path}
              for path in ("rotation", "translation")}
    take = Performance.model_validate({**details, **tracks})
    if not np.array_equal(take.times.astype("<f4"), clip.times):
        raise Fault(f"the keys of {name!r} are not on its {take.hz} Hz clock", _REWRITE)
    for node, sampler in shaped:
        targets = doc["meshes"][doc["nodes"][node]["mesh"]]["extras"]["targetNames"]
        weights = accessor(doc, binary, sampler["output"]).reshape(-1, len(targets))
        for target, row in zip(targets, weights.T):
            if target in take.controls and not np.array_equal(row, np.asarray(take.controls[target], dtype="<f4")):
                raise Fault(f"the shape key {target!r} does not follow the control of that name in {name!r}", _REWRITE)
    return take
