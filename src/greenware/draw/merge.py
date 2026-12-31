"""Draw each part and merge primitives by material, or by the part group for group slots."""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from greenware.draw.kinds import draw_shape, faces_with_their_normals, has_mesh
from greenware.draw.mesh import Mesh, place
from greenware.record.schema import DropRecord, PartsRecord, ShowFromRecord, SimplifyRecord


@dataclass
class Primitive:
    material: str
    mesh: Mesh  # in the asset's frame at rest, wherever it rides
    node: str | None = None  # the moving part's node it rides in; None for the asset's root
    slot: str | None = None  # opt-in group name; material remains the authored role
    swap_slot: str | None = None  # the swap slot whose own skinned mesh holds it (M1-51); None for the asset's mesh


@dataclass
class Level:
    index: int
    primitives: list[Primitive]
    nodes: list = field(default_factory=list)  # draw.nodes.Node, in part order
    sockets: list = field(default_factory=list)  # draw.nodes.Socket, in the order they were attached; level 0 only
    sizes: dict = field(default_factory=dict)  # with far levels: each drawn part's (width, area), for the switch
    skin_notes: dict | None = None  # with skin() requests: how each was met, for the sidecar (M2-01)
    images: list = field(default_factory=list)  # with unwrap(): each image's size and charts, in the record's order
    feet: dict = field(default_factory=dict)  # per-part basal corners when UV0 no longer encodes them
    ribbon_uv: dict = field(default_factory=dict)  # station and edge before texture packing, for a slide
    blend_uv: dict = field(default_factory=dict)  # natural pre-unwrap UVs per part, for levels(..., blend=True)
    wind_anchors: list | None = None  # Z by part in author metres, null for a fixed part
    card: bytes | None = None  # the two projected views, in one RGBA atlas
    reduction_m: float = 0.  # largest meshoptimizer error scaled to that part's longest side
    reduction_notes: list[tuple[int, str]] = field(default_factory=list)  # attempted level and transient diagnostic
    group_faces: dict[str, np.ndarray] = field(default_factory=dict)  # world faces for groups paired via replaces()

    @property
    def triangles(self) -> int:
        return sum(p.mesh.triangles for p in self.primitives)


GOLDEN = 0.6180339887498949


def world_transforms(record: PartsRecord, level: int = 0) -> list[np.ndarray]:
    """Each part's place in the asset at `level`. A part placed `along=` its parent starts on the parent as that
    level draws it (fewer segments and sides, and wider when thinned), turned in the curve's frame there;
    otherwise `at` and `turn` place it in its parent's frame."""
    from greenware.draw.bones import bone_frames
    from greenware.draw.growing import along
    from greenware.levels.rules import widened, widening

    frames = bone_frames(record) if record.bones else {}
    out: list[np.ndarray] = []
    for p in record.parts:
        if p.bone is not None:  # placed in its bone's frame (M0-20)
            out.append(frames[p.bone] @ place(p.at, p.turn))
            continue
        if p.along is not None:
            parent = record.parts[p.on]
            shape = widened(parent.shape.model_dump(), widening(record, parent.id, level))
            local = along(shape, p.along, p.turn, level)
        else:
            local = place(p.at, p.turn)
        out.append(out[p.on] @ local if p.on is not None else local)
    return out


GUST_TURNS_PER_M = 0.25  # a quarter turn of beat per metre along the wind


def phases(record: PartsRecord) -> list[float]:
    """Each part's root beat: each root part gets its own, spread by the golden ratio, and every part grown on
    it shares it. A vertex's beat adds the gust's (beat_at), so the beat follows place."""
    out: list[float] = []
    for p in record.parts:
        out.append(out[p.on] if p.on is not None else (p.id * GOLDEN) % 1.0)
    return out


def beat_at(root: float, positions: np.ndarray) -> np.ndarray:
    """The wind beat at rest positions in the asset: the root's,
    less a quarter turn a metre downwind (+X, the wind's way), as a gust running along the wind reaches the far
    side later. A beat is a function of place, so parts that touch move together where they meet and a leaf
    never moves apart from its stem, while the two sides of a wide crown sway out of step."""
    return root - GUST_TURNS_PER_M * positions[:, 0]


def draw_part_shape(shape: dict, level: int = 0, *, binary=None, levels=()) -> Mesh:
    """One part's shape in its own frame, as a build draws it: refused when a mesh in it faces against its normals.
    `greenware.draw` draws through this too (MS-13), so what it gives is what a build writes."""
    local = draw_shape(shape, level, binary=binary, levels=levels)
    if has_mesh(shape):
        faces_with_their_normals(local.positions, local.normals, local.indices, shape)
    return local


def _wind_anchors(parts, drawn, growing):
    """Anchor every descendant at the first growing foot, including a solid fruit.

    Measure on the original corner order before UV packing. The common case
    (all feet at zero, only growing shapes move) needs no extra sidecar data.
    """
    from greenware.draw.mesh import foot_corners

    roots = [None] * len(parts)
    meshes = {p.id: mesh for p, mesh in drawn}
    changed = False
    for part in parts:
        z = roots[part.on] if part.on is not None else None
        grows = part.shape.kind in growing
        if z is None and grows and part.id in meshes:
            mesh = meshes[part.id]
            corners = foot_corners(mesh.uv0[mesh.indices])
            basal = mesh.positions[mesh.indices.ravel()[corners]].astype(np.float32)
            z = float(np.unique(basal, axis=0)[:, 2].mean(dtype=float))
        roots[part.id] = z
        if (z is not None) != grows or (z is not None and z != 0.):
            changed = True
    return roots if changed else None


def _in_region(record, part, mesh):
    """Place a part's texture coordinates inside its tile without changing any of its vertex data."""
    from dataclasses import replace

    from greenware.errors import GreenwareError

    atlas = record.materials[part.material].atlas
    x, y, w, h = atlas.regions[part.region]
    uv = mesh.uv0
    if not np.all((uv >= -1e-6) & (uv <= 1 + 1e-6)):
        raise GreenwareError("BAD_RECORD", f"part {part.id} ({part.group}) has UVs outside atlas region {part.region}",
                             'Give it UVs in [0, 1], use a separate repeating material or unwrap its group '
                             'with mesh_uvs="unwrap" to replace authored mesh coordinates.')
    return replace(mesh, uv0=(np.clip(uv, 0, 1) * [w, h] + [x, y]) / atlas.size)


def draw_level(record: PartsRecord, level: int = 0, *, binary=None, group_slots: bool = False,
               skin_source: dict[int, Mesh] | None = None, steps: dict | None = None) -> Level:
    """The asset at one level: level 0 in full, a far level by the record's level rules (levels/rules.py).
    Attachment points are in level 0 only. With a blend, `steps` keeps each part's last reduction from one level's
    call to the next."""
    from greenware.draw.growing import KIND_OF
    from greenware.draw.nodes import nodes, sockets
    from greenware.levels.rules import area, block_leads, levels_of_bevels, present

    worlds = world_transforms(record, level)
    try:
        joints, rides = nodes(record, worlds)
        points = sockets(record, worlds, rides, joints) if level == 0 else []
    except ValueError as e:
        from greenware.errors import GreenwareError

        raise GreenwareError("BAD_RECORD", str(e), "rename the moving part's group or the attachment point") from None
    # Emit wind channels (`phase` and `kind`) only when the asset declares behaviour("wind").
    has_wind = any(b.name == "wind" for b in (record.behaviours or ()))
    beat = phases(record) if has_wind else None
    # Existing node boundaries stay in place. A material batch can be split into group slots.
    by_place: dict[tuple, list[Mesh]] = {}
    swap_of = record.slot_of_groups()
    states = record.damage_nodes()
    shown = present(record, level)
    proxies = set(block_leads(record, level).values())
    bevelled = levels_of_bevels(record)
    sizes: dict[int, tuple[float, float]] = {}
    drawn = []  # (part, mesh in the asset), for the skin weights
    rules = record.levels.rules if record.levels else {}
    skeleton = {bone.name: i for i, bone in enumerate(record.bones or ())}
    surfaces, jobs, job_ids = [], [], []
    for p, world in zip(record.parts, worlds):
        if not shown[p.id]:
            continue
        local, small_side = part_mesh(record, p, level, worlds, binary=binary, proxies=proxies, bevelled=bevelled)
        if p.per_vertex is not None:  # what the part's own functions gave for these vertices (M2-06)
            from greenware.draw.functions import attach

            attach(record, p, level, local, binary)
        reduce = rules.get(p.group)
        if isinstance(reduce, SimplifyRecord):
            jobs.append((local, reduce))
            job_ids.append(p.id)
        surfaces.append((p, world, local, small_side))
    reduction_m = 0.
    reduction_notes = []
    if jobs:
        from greenware.levels.meshopt import reduce_in_steps, reduce_with_reasons

        reduced = (reduce_in_steps(jobs, job_ids, level, steps) if level and record.levels.blend
                   else reduce_with_reasons(jobs, level))
    tracked_groups = set()
    if record.levels is not None:
        for g, r in record.levels.rules.items():
            if isinstance(r, ShowFromRecord) and r.replaces is not None:
                tracked_groups.add(g)
                tracked_groups.add(r.replaces)
    group_faces_raw: dict[str, list[np.ndarray]] = {}
    for p, world, local, small_side in surfaces:
        if isinstance(rules.get(p.group), SimplifyRecord):
            orig_tris = local.triangles
            local, error_m, reason = next(reduced)
            if level:
                if reason:
                    if local.triangles < orig_tris:
                        note = (f"At requested level {level}, simplify reduced part {p.id} ({p.group}) to "
                                f"{local.triangles} triangles ({local.triangles / orig_tris:.0%}). {reason}")
                    else:
                        note = (f"At requested level {level}, simplify kept all {local.triangles} triangles "
                                f"of part {p.id} ({p.group}). {reason}")
                    reduction_notes.append((level, note))
                # A planar retriangulation can be exact. Keep a positive switch even then.
                reduction_m = max(error_m, reduction_m, 1.e-5)
        if record.levels is not None:
            sizes[p.id] = (small_side, area(local.positions, local.indices))
        mesh = local.transformed(world)
        if p.group in tracked_groups and len(mesh.indices):
            group_faces_raw.setdefault(p.group, []).append(mesh.positions[mesh.indices.reshape(-1, 3)])
        if "weight_bones" in p.shape.params:
            # Source indices refer to the mesh's own table. A simplification
            # gathers whole vertex rows, including the two sides of a seam.
            names = p.shape.params["weight_bones"]
            indices = np.asarray([skeleton[name] for name in names], dtype=np.uint8)
            mesh.joints = np.where(mesh.weights > 0, indices[mesh.joints], 0)
        mesh.values["part"] = np.full(len(mesh.positions), float(p.id))
        for name, value in (p.values or {}).items():
            mesh.values[name] = np.full(len(mesh.positions), value)
        if beat is not None:
            mesh.values["phase"] = beat_at(beat[p.id], mesh.positions)  # the asset's frame, at rest
            mesh.values["kind"] = np.full(len(mesh.positions), float(KIND_OF.get(p.shape.kind, 0)))
        place_key = (states.get(p.group, rides[p.id]), p.material, p.group if group_slots else None)
        if swap_of:  # each swap slot's own mesh, apart from the asset's (M1-51)
            place_key += (swap_of.get(p.group),)
        by_place.setdefault(place_key, []).append(mesh)
        drawn.append((p, mesh))
    notes = None
    if record.bones:
        from greenware.draw.skin import skin

        if level == 0:
            notes = skin(record, drawn)
            if skin_source is not None:
                skin_source.update((p.id, mesh) for p, mesh in drawn)
        else:
            from greenware.draw.transfer import from_surface
            from greenware.errors import GreenwareError

            if not skin_source:
                skin_source = {}
                draw_level(record, binary=binary, skin_source=skin_source)
            for p, mesh in drawn:
                rule = rules.get(p.group)
                # An explicitly retained, author-weighted mesh already carries its
                # own rows. Reprojecting them could weld a coincident skin seam.
                retained = ("weight_bones" in p.shape.params and mesh.joints is not None
                            and (rule == "keep" or isinstance(rule, (DropRecord, ShowFromRecord))))
                if not retained and has_mesh(p.shape.model_dump()) and not isinstance(rule, SimplifyRecord):
                    from greenware.author.levels import rule_argument

                    if "weight_bones" in p.shape.params:
                        keep = rule_argument(p.group, "'keep'")
                        raise GreenwareError("BAD_RECORD", f"far levels need a rule for authored skin on part "
                                             f"{p.id} ({p.group})",
                                             f"use {keep} in levels(), simplify(.5) or drop(from_level=...)")
                    raise GreenwareError("BAD_RECORD", f"far levels for skinned mesh part {p.id} ({p.group}) "
                                         "need simplify", f"use {rule_argument(p.group, 'simplify(.5)')} in levels(), use a drawn kind "
                                         "or drop the group from level 1")
                if mesh.joints is None:
                    mesh.joints, mesh.weights = from_surface(skin_source[p.id], mesh.positions)
    anchors = _wind_anchors(record.parts, drawn, KIND_OF) if has_wind and level == 0 else None
    feet, ribbon_uv, blend_uv = {}, {}, {}
    want_blend = bool(record.levels and record.levels.blend)
    if record.unwrap or any(mat.atlas for mat in (record.materials or {}).values()):
        from greenware.draw.mesh import foot_corners

        laid = {}
        if record.unwrap:  # after skinning, whose weights the new vertices carry along
            from greenware.draw.unwrap import level_uvs

            laid, images = level_uvs(record, level, drawn, binary=binary, worlds=worlds)
        for part, old in drawn:
            if part.region is not None:
                laid[part.id] = _in_region(record, part, laid.get(part.id, old))
            if (part.id in laid and part.shape.kind == "ribbon"
                    and any(b.name == "level_slide" for b in record.behaviours or ())):
                original = {tuple(point): uv for point, uv in zip(old.positions, old.uv0)}
                ribbon_uv[part.id] = np.array([original[tuple(point)] for point in laid[part.id].positions])
            if part.id in laid and want_blend:
                new_m = laid[part.id]
                if len(new_m.positions) == len(old.positions) and np.array_equal(new_m.positions, old.positions):
                    blend_uv[part.id] = old.uv0.copy()
                else:
                    by_pn = {(tuple(p_), tuple(n_)): u_ for p_, n_, u_ in zip(old.positions, old.normals, old.uv0)}
                    by_p = {tuple(p_): u_ for p_, u_ in zip(old.positions, old.uv0)}
                    blend_uv[part.id] = np.array([
                        by_pn.get((tuple(p_), tuple(n_)), by_p[tuple(p_)])
                        for p_, n_ in zip(new_m.positions, new_m.normals)
                    ])
            if (part.id not in laid or part.shape.kind not in ("ribbon", "stem", "tube")
                    or (part.on is None and not has_wind)):
                continue
            # Packing can split vertices and reorder triangles. Record a corner per
            # basal position in the new triangle order. Measure still uses the GLB positions.
            face_ids = old.indices.ravel()[foot_corners(old.uv0[old.indices])]
            basal = set(map(tuple, old.positions[face_ids]))
            new = laid[part.id]
            corners = []
            for corner, point in enumerate(new.positions[new.indices.ravel()]):
                key = tuple(point)
                if key in basal:
                    basal.remove(key)
                    corners.append(corner)
            feet[str(part.id)] = corners
        swap = {id(mesh): laid[p.id] for p, mesh in drawn if p.id in laid}
        by_place = {k: [swap.get(id(m), m) for m in v] for k, v in by_place.items()}
    order = {None: -1, **{n.name: i for i, n in enumerate(joints)}}
    for i, state in enumerate(record.damage_states(), len(joints)):
        if not any(k[0] == state.node for k in by_place):
            from greenware.errors import GreenwareError

            raise GreenwareError("BAD_RECORD", f"damage state {state.name} has no geometry at level {level}",
                                 "keep at least one part of every state at every distance")
        order[state.node] = i
    places = sorted(by_place, key=lambda k: order[k[0]])  # the root first, then the nodes in part order
    if swap_of:  # the asset's own mesh first, then each slot's, in the order the slots were named
        rank = {None: -1, **{s.name: i for i, s in enumerate(record.slots)}}
        places = sorted(places, key=lambda k: rank[k[3]])
    prims = [Primitive(k[1], _concat(by_place[k]), k[0], k[2], *k[3:]) for k in places]
    group_faces = {g: np.concatenate(parts) for g, parts in group_faces_raw.items()}
    return Level(level, prims, joints, points, sizes, notes, images if record.unwrap else [], feet, ribbon_uv,
                 blend_uv, anchors, reduction_m=reduction_m, reduction_notes=reduction_notes, group_faces=group_faces)


def part_mesh(record: PartsRecord, p, level: int, worlds, *, binary, proxies, bevelled) -> tuple[Mesh, float | None]:
    """One part as `level` draws it, in the part's own frame, and its smallest side when the asset has far levels.
    The build draws with it, and so does the program's own process when a part's colours or values come from a
    function (draw/functions.py), so the function is given the very vertices the build stores its answers on."""
    from greenware.levels.rules import widened, widening, width

    shape = widened(p.shape.model_dump(), widening(record, p.id, level))
    own = set(p.values or {}) | set(p.per_vertex.values if p.per_vertex is not None else {})
    both = sorted(own & _mesh_value_names(shape))
    if both:
        from greenware.errors import GreenwareError

        raise GreenwareError("BAD_RECORD", f"part {p.id} ({p.group}) sets {', '.join(both)} in values=, which a "
                             "mesh in its shape already carries per vertex", "rename one of them, or set it in one place")
    if p.per_vertex is not None and p.per_vertex.colors is not None and _mesh_has_colors(shape):
        from greenware.errors import GreenwareError

        raise GreenwareError("BAD_RECORD", f"part {p.id} ({p.group}) sets colors=, and a mesh in its shape already "
                             "carries colours per vertex", "give the colours in one place: the mesh's or the part's")
    small_side = None
    if p.id in proxies:
        from greenware.levels.block import block_mesh

        local, small_side = block_mesh(record, p.id, worlds, binary)
    else:
        try:
            rule = record.levels.rules.get(p.group) if record.levels else None
            # Each reduction starts with the same full-detail mesh, including values from the program.
            local = draw_part_shape(shape, 0 if isinstance(rule, SimplifyRecord) else level,
                                    binary=binary, levels=bevelled.get(p.id, ()))
        except ValueError as e:
            from greenware.errors import GreenwareError

            # Keep the next step of a fault that has one.
            step = getattr(e, "next", "") or "change that part's shapes or sizes"
            raise GreenwareError("BAD_GEOMETRY", f"part {p.id} ({p.group}) cannot be drawn"
                                 f"{f' at far level {level}' if level else ''}: {e}", step) from None
        if record.levels is not None:
            small_side = width(shape, local.positions)
    return local, small_side


def _mesh_has_colors(shape: dict) -> bool:
    """Whether any mesh in a shape's tree carries its own vertex colours, from the record."""
    own = shape["kind"] == "mesh" and "colors" in (shape.get("params") or {})
    return own or any(_mesh_has_colors(o) for o in shape.get("operands") or [])


def _mesh_value_names(shape: dict) -> set[str]:
    """The per-vertex value names every mesh in a shape's tree carries, from the record."""
    own = set((shape.get("params") or {}).get("values") or {}) if shape["kind"] == "mesh" else set()
    return own.union(*(_mesh_value_names(o) for o in shape.get("operands") or []))


def _concat(meshes: list[Mesh]) -> Mesh:
    offsets = np.cumsum([0] + [len(m.positions) for m in meshes[:-1]])
    names = sorted(set().union(*(m.values for m in meshes)))
    has_colors = any(m.colors is not None for m in meshes)
    colors = (
        np.concatenate([m.colors if m.colors is not None else np.ones((len(m.positions), 4), dtype=np.float32)
                        for m in meshes])
        if has_colors else None
    )
    has_next = any(m.next_positions is not None for m in meshes)
    next_positions = (
        np.concatenate([m.next_positions if m.next_positions is not None else m.positions for m in meshes])
        if has_next else None
    )
    next_normals = (
        np.concatenate([m.next_normals if m.next_normals is not None else m.normals for m in meshes])
        if has_next else None
    )
    return Mesh(
        np.concatenate([m.positions for m in meshes]),
        np.concatenate([m.normals for m in meshes]),
        np.concatenate([m.uv0 for m in meshes]),
        np.concatenate([m.indices + o for m, o in zip(meshes, offsets)]).astype(np.uint32),
        {n: np.concatenate([m.values.get(n, np.zeros(len(m.positions))) for m in meshes]) for n in names},
        np.concatenate([m.joints for m in meshes]) if meshes[0].joints is not None else None,
        np.concatenate([m.weights for m in meshes]) if meshes[0].weights is not None else None,
        colors,
        next_positions,
        next_normals,
        np.concatenate([m.next_uv0 if m.next_uv0 is not None else m.uv0 for m in meshes]) if has_next else None,
    )
