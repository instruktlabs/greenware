"""Unwrapped UVs for made things, so a texture lies on them at a stated density (a proposal, 12 December 2026).

The rule for seams, in plain words: a chart ends where the drawn surface creases, and nowhere else it can avoid.
The drawn mesh already splits its vertices where normals split, so each connected piece of it is one smooth
region: a box's six faces, a wall's front, back and each side of each opening. A flat region is laid flat exactly,
by projecting it onto its own plane, so every texel on it is square and the density is the one asked for; its V
runs up the slope (or along +Y on a level face) and U to the right, seen from outside. A curved region (a tube's
side, a sweep) is given to xatlas, which may cut it once more so it lies flat, with a little stretch. xatlas then
packs every chart, unturned, into one square image, with a gap of PADDING texels between charts and at the edge.

Stored UVs are rounded to STEP, and each chart's place is recomputed from xatlas's whole-texel placement, so what
is stored depends on xatlas's choices and not on the last bits of its arithmetic. xatlas is imported only here,
and only when a program asks for unwrapping.
"""
from __future__ import annotations

import hashlib
import sys
from dataclasses import dataclass

import numpy as np

from greenware.draw.mesh import Mesh

STEP = 2.0 ** -20  # stored UVs are whole multiples of this: about a thousandth of a texel at 1024
PADDING = 4  # texels between charts and at the image edge. Check filtering at the intended distance.
FLAT = 1.0 - 1e-7  # a region whose faces' normals all lie within about 0.03 degrees of its mean is flat
FIX = 1e-3  # most a chart's packed texels may differ from its own coordinates moved whole, in texels
REQUIREMENT = "xatlas>=0.0.11"


def xatlas_module():
    """xatlas, or a refusal whose install command works from anywhere."""
    try:
        import xatlas
    except ImportError:
        from greenware.errors import GreenwareError

        raise GreenwareError(
            "MISSING_PACKAGE", "the program asks for unwrapped UVs (unwrap()), and xatlas, which makes them, is not "
            "installed here",
            f'install it for the Python Greenware runs on, with `uv pip install --python "{sys.executable}" '
            f'"{REQUIREMENT}"`, or take unwrap() out of the program, and build again') from None
    return xatlas


def xatlas_version() -> str:
    from importlib import metadata

    return metadata.version("xatlas")


def regions(indices: np.ndarray, n_vertices: int) -> np.ndarray:
    """Each triangle's region: triangles that share a vertex share a region. Numbered from 0 in the order of each
    region's first triangle."""
    label = np.arange(n_vertices)
    tri = indices.astype(np.int64)
    while True:
        low = label[tri].min(axis=1)
        new = label.copy()
        for c in range(3):
            np.minimum.at(new, tri[:, c], low)
        new = new[new]  # follow each label to its own
        if np.array_equal(new, label):
            break
        label = new
    first = label[tri[:, 0]]
    _, order = np.unique(first, return_index=True)
    rank = np.empty(len(order), dtype=np.int64)
    rank[np.argsort(order)] = np.arange(len(order))
    return rank[np.searchsorted(np.unique(first), first)]


def _face_normals(p: np.ndarray, tri: np.ndarray) -> np.ndarray:
    return np.cross(p[tri[:, 1]] - p[tri[:, 0]], p[tri[:, 2]] - p[tri[:, 0]])


def flat_basis(p: np.ndarray, tri: np.ndarray) -> np.ndarray | None:
    """(u, v) unit axes laying a flat region onto its plane, or None when the region is not flat."""
    n = _face_normals(p, tri)
    length = np.linalg.norm(n, axis=1)
    keep = length > 1e-12
    if not keep.any():
        return None
    unit = n[keep] / length[keep, None]
    mean = n[keep].sum(axis=0)
    if np.linalg.norm(mean) < 1e-12:  # faces turned every way, as on a closed piece: not flat
        return None
    mean /= np.linalg.norm(mean)
    if float((unit @ mean).min()) < FLAT:
        return None
    up = np.array([0.0, 1.0, 0.0]) if abs(mean[2]) > 0.999 else np.array([0.0, 0.0, 1.0])
    v = up - (up @ mean) * mean
    v /= np.linalg.norm(v)
    u = np.cross(v, mean)
    return np.stack([u, v])


@dataclass
class Chart:
    part: int  # which of the meshes given
    source: np.ndarray  # (k,) each chart vertex's vertex in that mesh
    tri: np.ndarray  # (t, 3) into this chart's vertices
    uv: np.ndarray  # (k, 2) in metres, image-wise: x to the right, y down the image, from (0, 0)


def _image_wise(uv: np.ndarray, tri: np.ndarray) -> np.ndarray:
    """A chart moved to start at (0, 0), and mirrored in x if its triangles would show the texture mirrored.
    Seen from outside a face is counter-clockwise; with y down the image it must then be clockwise."""
    a, b, c = uv[tri[:, 0]], uv[tri[:, 1]], uv[tri[:, 2]]
    signed = ((b[:, 0] - a[:, 0]) * (c[:, 1] - a[:, 1]) - (b[:, 1] - a[:, 1]) * (c[:, 0] - a[:, 0])).sum()
    if signed > 0:
        uv = uv * np.array([-1.0, 1.0])
    return uv - uv.min(axis=0)


def charts_of(meshes: list[Mesh], xatlas, authored=()) -> list[Chart]:
    """Each mesh's charts: its flat regions laid flat, its curved ones cut and laid flat by xatlas, all curved
    regions together. In the meshes' order, and each mesh's regions in the order of their first triangle."""
    slots: list = []  # a list of charts, or the index of a curved region waiting for xatlas
    curved: list = []
    for m_i, mesh in enumerate(meshes):
        tri = mesh.indices.astype(np.int64)
        label = regions(tri, len(mesh.positions))
        order = np.argsort(label, kind="stable")
        bounds = np.searchsorted(label[order], np.arange(int(label.max()) + 2 if len(label) else 1))
        for r in range(len(bounds) - 1):
            faces = tri[order[bounds[r]:bounds[r + 1]]]
            used, local = np.unique(faces, return_inverse=True)
            local = local.reshape(-1, 3)
            p = mesh.positions[used].astype(np.float64)
            if float(np.linalg.norm(_face_normals(p, local), axis=1).sum()) < 1e-12:  # no area: a point in the image
                slots.append([Chart(m_i, used, local, np.zeros((len(used), 2)))])
                continue
            basis = flat_basis(p, local)
            if basis is not None:
                uv = (p @ basis.T) * np.array([1.0, -1.0])  # V up the face is up the image: y down
                slots.append([Chart(m_i, used, local, _image_wise(uv, local))])
                continue
            slots.append(len(curved))
            curved.append((m_i, used, local, p, mesh.normals[used]))
    laid = _curved(curved, xatlas) if curved else []
    if authored:
        from greenware.draw.conformal import conformal

        for group in laid:
            for chart in group:
                if chart.part in authored:
                    points = meshes[chart.part].positions[chart.source]
                    chart.uv = conformal(points, chart.tri, chart.uv)
    return [c for slot in slots for c in (laid[slot] if isinstance(slot, int) else slot)]


# The ways xatlas is asked to cut a curved region, tried in turn; for each region the one that stretches its texels
# least is kept (the first, when two tie). Each is fixed, so the choice is the same on every run and machine.
CUTS = ({}, {"max_iterations": 4}, {"max_cost": 0.5}, {"max_iterations": 8, "normal_deviation_weight": 0.5})
CURVED_PER_METRE = 1024.0  # the texels a metre xatlas is asked for while it lays curved regions flat: only their
# shapes are kept, not where it puts them


def _curved_key(local: np.ndarray, p: np.ndarray, normals: np.ndarray) -> bytes:
    """Canonical translation-invariant key for deduplicating identical curved regions before xatlas."""
    origin = p.min(axis=0)
    h = hashlib.sha256()
    h.update(np.ascontiguousarray(np.round(p - origin, 6), dtype="<f4").tobytes())
    h.update(np.ascontiguousarray(np.round(normals, 5), dtype="<f4").tobytes())
    h.update(np.ascontiguousarray(local, dtype="<u4").tobytes())
    return h.digest()


def _curved(items: list, xatlas) -> list[list[Chart]]:
    """Curved regions cut and laid flat by xatlas, in metres, each as its own mesh of one atlas for each cut in
    CUTS: for each region, the cut whose worst texel is least oblong and whose density varies least.
    Identical regions (up to translation) are parametrized once and cloned for packing."""
    from greenware.measure.uvs import triangle_measures

    unique_items: list = []
    key_to_uid: dict[bytes, int] = {}
    item_to_uid: list[int] = []
    for item in items:
        _, _, local, p, normals = item
        key = _curved_key(local, p, normals)
        uid = key_to_uid.get(key)
        if uid is None:
            uid = len(unique_items)
            key_to_uid[key] = uid
            unique_items.append(item)
        item_to_uid.append(uid)

    best: list = [None] * len(unique_items)
    score = [np.inf] * len(unique_items)
    for cut in CUTS:
        atlas = xatlas.Atlas()
        for _, _, local, p, normals in unique_items:
            atlas.add_mesh(p.astype(np.float32), local.astype(np.uint32), np.asarray(normals, np.float32))
        chart_options = xatlas.ChartOptions()
        chart_options.normal_seam_weight = 2000.0  # never cut across where the region's own normals split
        chart_options.fix_winding = True
        for name, value in cut.items():
            setattr(chart_options, name, value)
        pack = xatlas.PackOptions()
        pack.texels_per_unit = CURVED_PER_METRE
        pack.rotate_charts = False
        pack.rotate_charts_to_axis = False
        atlas.generate(chart_options, pack)
        scale = np.array([atlas.width, atlas.height]) / CURVED_PER_METRE
        for u, (_, _, _, p, _) in enumerate(unique_items):
            vmap, tri, uv = atlas.get_mesh(u)
            _, chart_of = atlas.get_mesh_vertex_assignment(u)
            metres = uv.astype(np.float64) * scale
            _, density, stretch = triangle_measures(p[vmap][tri], metres[tri], 1)
            if not np.isfinite(density).any():
                continue
            mark = float(np.nanmax(stretch)) * float(np.nanmax(density) / np.nanmin(density))
            if mark < score[u] - 1e-9:
                best[u], score[u] = (vmap, tri, chart_of, metres), mark

    # Pre-split each unique region's charts once, then instantiate for every copy.
    templates: list[list[tuple[np.ndarray, np.ndarray, np.ndarray]]] = []
    for u in range(len(unique_items)):
        if best[u] is None:
            raise ValueError("xatlas could not lay a curved region flat")
        vmap, tri, chart_of, metres = best[u]
        tpl = []
        for c in np.unique(chart_of):
            faces = tri[chart_of[tri[:, 0]] == c].astype(np.int64)
            verts, inner = np.unique(faces, return_inverse=True)
            inner = inner.reshape(-1, 3)
            tpl.append((vmap[verts], inner, _image_wise(metres[verts], inner)))
        templates.append(tpl)

    out = []
    for k, (m_i, used, _, _, _) in enumerate(items):
        tpl = templates[item_to_uid[k]]
        out.append([Chart(m_i, used[src_local], inner, uv_pts.copy()) for src_local, inner, uv_pts in tpl])
    return out


@dataclass
class Packed:
    meshes: list[Mesh]  # the meshes given, split where charts meet, with UV0 in the image
    size: int  # the square image's width and height, in texels
    charts: int
    chart_of: list[np.ndarray]  # each mesh's triangles' chart, numbered across the atlas
    raw: str = ""  # SHA-256 of xatlas's own packed UVs and its atlas's width and height, before they are made stable
    sources: list = None  # each mesh's vertices' vertex in the mesh given


def pack(meshes: list[Mesh], texels_per_metre: float, size: int | None, max_size: int, *, authored=()) -> Packed:
    """Unwrap these meshes (in the asset's frame, at rest, in metres) into one square image together."""
    from greenware.errors import Fault

    xatlas = xatlas_module()
    charts = charts_of(meshes, xatlas, authored)
    uv = np.concatenate([c.uv for c in charts])
    starts = np.cumsum([0] + [len(c.uv) for c in charts])
    tri = np.concatenate([c.tri + s for c, s in zip(charts, starts)])
    ids = np.concatenate([np.full(len(c.tri), i) for i, c in enumerate(charts)])
    atlas = xatlas.Atlas()
    atlas.add_uv_mesh(uv.astype(np.float32), tri.astype(np.uint32), ids.astype(np.uint32).reshape(-1, 1))
    options = xatlas.PackOptions()
    options.texels_per_unit = float(texels_per_metre)
    options.padding = PADDING
    options.rotate_charts = False  # a wall's texture stays upright
    options.rotate_charts_to_axis = False
    options.bilinear = True
    if size is not None:
        options.resolution = int(size) - 2 * PADDING
    atlas.generate(xatlas.ChartOptions(), options)
    if atlas.atlas_count != 1:
        from greenware.errors import Fault

        raise Fault(f"unwrap(): the charts do not fit one {size} by {size} image at {texels_per_metre:g} texels a "
                    "metre", "give a larger size=, a lower texels_per_metre=, or unwrap fewer groups together")
    vmap, out_tri, out_uv = atlas.get_mesh(0)
    if not np.array_equal(out_tri.astype(np.int64), tri) or not np.array_equal(vmap, np.arange(len(uv))):
        raise Fault("unwrap(): xatlas split or merged the charts it was given to pack",
                    "unwrap fewer groups together, and if it stays, report it")
    import hashlib

    raw = hashlib.sha256(np.ascontiguousarray(out_uv, "<f4").tobytes()
                         + np.array([atlas.width, atlas.height], "<u4").tobytes()).hexdigest()
    texels = out_uv.astype(np.float64) * np.array([atlas.width, atlas.height])
    width = max(atlas.width, atlas.height) + 2 * PADDING
    side = size if size is not None else 1 << max(0, int(np.ceil(np.log2(width))))
    if side > max_size:
        from greenware.errors import Fault

        raise Fault(f"unwrap(): at {texels_per_metre:g} texels a metre the charts need a {side} by {side} image, "
                    f"more than the {max_size} by {max_size} a texture may be",
                    "give a lower texels_per_metre=, or unwrap fewer groups together")
    # xatlas stretches each chart a little along each axis, to whole texels, which would make a thin strip's texels
    # oblong. Only where it put each chart is kept: the chart's own corner, on a half texel. The chart itself, in
    # 64 bits and unstretched, is never larger than the space xatlas gave it, so the padding holds.
    final = np.empty_like(texels)
    for i, c in enumerate(charts):
        rows = slice(starts[i], starts[i + 1])
        mine = uv[rows] * texels_per_metre
        corner = np.round(texels[rows].min(axis=0) * 2.0) / 2.0
        final[rows] = mine + corner
        if (final[rows].max(axis=0) > texels[rows].max(axis=0) + FIX).any():
            raise Fault("unwrap(): xatlas gave a chart less room than it takes, so charts would overlap",
                        "give a larger size= or a lower texels_per_metre=, or leave size= out")
    final = np.round((final + PADDING) / side / STEP) * STEP
    # Back to each mesh, a vertex for each chart a vertex is in.
    out_meshes, chart_of, sources = [], [], []
    for m_i, mesh in enumerate(meshes):
        mine = [i for i, c in enumerate(charts) if c.part == m_i]
        source = np.concatenate([charts[i].source for i in mine]) if mine else np.zeros(0, np.int64)
        rows = np.concatenate([np.arange(starts[i], starts[i + 1]) for i in mine]) if mine else source
        faces = np.concatenate([charts[i].tri + o for i, o in
                                zip(mine, np.cumsum([0] + [len(charts[i].uv) for i in mine[:-1]]))]) if mine else \
            np.zeros((0, 3), np.int64)
        out_meshes.append(_remapped(mesh, source, final[rows], faces))
        sources.append(source)
        chart_of.append(np.concatenate([np.full(len(charts[i].tri), i) for i in mine]) if mine else
                        np.zeros(0, np.int64))
    return Packed(out_meshes, side, len(charts), chart_of, raw, sources)


def _remapped(mesh: Mesh, source: np.ndarray, uv: np.ndarray, faces: np.ndarray) -> Mesh:
    """`mesh` with its vertices taken by `source`, its UV0 `uv` and its triangles `faces`."""
    def take(a):
        return None if a is None else a[source]

    return Mesh(mesh.positions[source], mesh.normals[source], uv, faces.astype(np.uint32),
                {k: v[source] for k, v in mesh.values.items()}, take(mesh.joints), take(mesh.weights),
                take(mesh.colors))


def own_uvs(shape) -> bool:
    """Whether a part's shape holds a mesh() that gives its own UV0."""
    d = shape if isinstance(shape, dict) else shape.model_dump()
    own = d["kind"] == "mesh" and "uv0" in (d.get("params") or {})
    return own or any(own_uvs(o) for o in d.get("operands") or [])


def unwrapped_parts(record, u) -> list[int]:
    """The parts one unwrap() lays into its image, in part order."""
    return [p.id for p in record.parts
            if p.group in u.groups and (u.mesh_uvs == "unwrap" or not own_uvs(p.shape))]


def check_rules(record) -> None:
    """A block() far level replaces a group with one box, and show_from() draws a group only past level 0, where
    the image is made: neither can keep the image, so both are refused."""
    from greenware.errors import GreenwareError
    from greenware.levels.rules import present, rule
    from greenware.measure.uvs import _names
    from greenware.record.schema import BlockRecord, ShowFromRecord

    visible = present(record, 0)
    for u in record.unwrap or []:
        ids = unwrapped_parts(record, u)
        if not ids:
            raise GreenwareError(
                "BAD_RECORD", f"unwrap() has nothing to pack. All parts in {_names(u.groups)} keep their own UVs.",
                'Remove this unwrap() to keep the authored UVs, or pass mesh_uvs="unwrap" to replace them.')
        for g in u.groups:
            given = rule(record, g)
            if isinstance(given, BlockRecord):
                raise GreenwareError(
                    "BAD_RECORD", f"group {g} is unwrapped and its far levels are a block(): one box in place of the "
                    "group cannot keep the image its parts are laid into",
                    f"give {g} keep, thin or drop() in levels(), or leave it out of unwrap()")
            if isinstance(given, ShowFromRecord):
                raise GreenwareError(
                    "BAD_RECORD", f"group {g} is unwrapped and shown only from a far level (show_from()): the image is "
                    "laid out at full detail, where it is not drawn",
                    f"leave {g} out of unwrap(), or give it keep, thin or drop() in levels()")
        for i in ids:
            if visible[i]:
                continue
            part = ancestor = record.parts[i]
            while ancestor.on is not None and not visible[ancestor.on]:
                ancestor = record.parts[ancestor.on]
            raise GreenwareError(
                "BAD_RECORD", f"unwrap() needs {part.group} at full detail. Its parent group {ancestor.group} "
                "hides it there with show_from().",
                f"Give {ancestor.group} keep in levels(), or leave {part.group} out of unwrap().")


def level_uvs(record, level: int, drawn: list, *, binary, worlds) -> tuple[dict[int, Mesh], list[dict]]:
    """The unwrapped parts' meshes at `level`, by part id, for the parts `drawn` holds (part, mesh in the asset at
    rest), and each image's size and charts. Level 0 is packed; a far level takes level 0's image, each of its
    triangles laid on the chart of level 0 nearest it, so one texture serves every level."""
    from greenware.errors import Fault, GreenwareError
    from greenware.record.limits import LIMITS

    if not record.unwrap:
        return {}, []
    check_rules(record)
    xatlas_module()
    by_id = {p.id: mesh for p, mesh in drawn}
    out: dict[int, Mesh] = {}
    images = []
    key = hashlib.sha256(record.model_dump_json().encode()).hexdigest()
    for k, u in enumerate(record.unwrap):
        ids = unwrapped_parts(record, u)
        packed, shown = _LAST.get((key, k), (None, None))
        if packed is None:
            if level == 0:
                meshes = [by_id[i] for i in ids if i in by_id]
                shown = [i for i in ids if i in by_id]
            else:
                meshes, shown = _level_zero(record, ids, binary)
            try:
                from greenware.draw.kinds import has_mesh

                # Binary mesh coordinates have already been narrowed to float32. Refit these
                # charts in double precision before packing. Keep procedural layouts stable.
                authored = {j for j, i in enumerate(shown) if has_mesh(record.parts[i].shape.model_dump())}
                packed = pack(meshes, u.texels_per_metre, u.size, LIMITS["texture_dim"], authored=authored)
            except Fault as e:
                raise GreenwareError("BAD_GEOMETRY", str(e), getattr(e, "next", "") or
                                     "give a larger size=, a lower texels_per_metre=, or unwrap fewer groups together"
                                     ) from None
            if not any(key == done for done, _ in _LAST):
                _LAST.clear()  # only the record being built is kept
            _LAST[(key, k)] = (packed, shown)
        if level == 0:  # the meshes packed carry what these do (values, skin) only when drawn here: lay them again
            packed = _relaid(packed, [by_id[i] for i in shown])
        image = {"size": packed.size, "charts": packed.charts}
        actual = {record.parts[i].group for i in shown}
        if actual != set(u.groups):
            image["groups"] = [group for group in u.groups if group in actual]
        images.append(image)
        if level == 0:
            out.update(zip(shown, packed.meshes))
            continue
        zero = {i: (m, c) for i, m, c in zip(shown, packed.meshes, packed.chart_of)}
        worlds0 = _worlds(record, 0)
        for i in ids:
            if i in by_id and i in zero:
                move = worlds0[i] @ np.linalg.inv(worlds[i])
                out[i] = transfer(by_id[i], move, *zero[i], size=packed.size)
    return out, images


# Level 0's packing of the record being built, by (the record's digest, which unwrap()), so its far levels and a
# second drawing of level 0 do not pack again. A packing depends on nothing but the record.
_LAST: dict = {}


def _relaid(packed: Packed, drawn: list[Mesh]) -> Packed:
    """A packing's UVs and splits put on meshes drawn again from the same record, with what those carry."""
    meshes = [_remapped(d, s, m.uv0, m.indices) for d, m, s in zip(drawn, packed.meshes, packed.sources)]
    return Packed(meshes, packed.size, packed.charts, packed.chart_of, packed.raw, packed.sources)


def _worlds(record, level):
    from greenware.draw.merge import world_transforms

    return world_transforms(record, level)


def _level_zero(record, ids, binary) -> tuple[list[Mesh], list[int]]:
    """The parts `ids` as level 0 draws them, in the asset at rest."""
    from greenware.draw.merge import part_mesh
    from greenware.levels.rules import block_leads, levels_of_bevels, present

    worlds = _worlds(record, 0)
    shown = present(record, 0)
    proxies = set(block_leads(record, 0).values())
    bevelled = levels_of_bevels(record)
    keep = [i for i in ids if shown[i]]
    meshes = [part_mesh(record, record.parts[i], 0, worlds, binary=binary, proxies=proxies,
                        bevelled=bevelled)[0].transformed(worlds[i]) for i in keep]
    return meshes, keep


def _closest(q: np.ndarray, a: np.ndarray, b: np.ndarray, c: np.ndarray) -> np.ndarray:
    """Squared distance from point q to each triangle (a, b, c), (t, 3) arrays (Ericson's region tests)."""
    ab, ac, ap = b - a, c - a, q - a
    d1, d2 = (ab * ap).sum(1), (ac * ap).sum(1)
    bp = q - b
    d3, d4 = (ab * bp).sum(1), (ac * bp).sum(1)
    cp = q - c
    d5, d6 = (ab * cp).sum(1), (ac * cp).sum(1)
    va, vb, vc = d3 * d6 - d5 * d4, d5 * d2 - d1 * d6, d1 * d4 - d3 * d2
    with np.errstate(divide="ignore", invalid="ignore"):
        denom = va + vb + vc
        v = np.where(denom != 0, vb / denom, 0.0)
        w = np.where(denom != 0, vc / denom, 0.0)
        point = a + ab * v[:, None] + ac * w[:, None]  # inside the face
        t_ab = np.clip(np.where(d1 - d3 != 0, d1 / (d1 - d3), 0.0), 0, 1)
        t_ac = np.clip(np.where(d2 - d6 != 0, d2 / (d2 - d6), 0.0), 0, 1)
        t_bc = np.clip(np.where((d4 - d3) + (d5 - d6) != 0, (d4 - d3) / ((d4 - d3) + (d5 - d6)), 0.0), 0, 1)
    edges = [a + ab * t_ab[:, None], a + ac * t_ac[:, None], b + (c - b) * t_bc[:, None]]
    inside = (va >= 0) & (vb >= 0) & (vc >= 0) & (denom > 0)
    best = np.where(inside, ((point - q) ** 2).sum(1), np.inf)
    for e in edges:
        best = np.where(inside, best, np.minimum(best, ((e - q) ** 2).sum(1)))
    return best


def _laid(q: np.ndarray, a, b, c, ua, ub, uc) -> np.ndarray:
    """The UV of q on triangle (a, b, c), projected onto its plane: its weights there, not clamped."""
    ab, ac, aq = b - a, c - a, q - a
    d00, d01, d11 = ab @ ab, ab @ ac, ac @ ac
    d20, d21 = aq @ ab, aq @ ac
    den = d00 * d11 - d01 * d01
    v = (d11 * d20 - d01 * d21) / den
    w = (d00 * d21 - d01 * d20) / den
    return ua + (ub - ua) * v + (uc - ua) * w


def _on_chart(uv, triangles, size):
    """Keep a projected point on this chart. Project onto the closest UV edge when the plane
    extrapolates outside it. Ignore only roundoff at the seam, never use the atlas border as a chart."""
    edges = np.roll(triangles, -1, axis=1) - triangles
    offsets = uv - triangles
    side = edges[:, :, 0] * offsets[:, :, 1] - edges[:, :, 1] * offsets[:, :, 0]
    if np.any((side >= 0).all(axis=1) | (side <= 0).all(axis=1)):
        return uv
    lengths = (edges * edges).sum(axis=2)
    t = np.clip((offsets * edges).sum(axis=2) / np.maximum(lengths, 1e-30), 0, 1)
    projected = (triangles + t[:, :, None] * edges).reshape(-1, 2)
    gap = ((uv - projected) ** 2).sum(axis=1)
    closest = int(gap.argmin())
    if gap[closest] <= (STEP * 2)**2 and (uv >= PADDING / size).all() and (uv <= 1 - PADDING / size).all():
        return uv
    return projected[closest]


def transfer(far: Mesh, move: np.ndarray, zero: Mesh, chart_of: np.ndarray, *, size: int) -> Mesh:
    """A far level's part given level 0's UVs: each far triangle goes to the chart of level 0 nearest its middle
    among faces turned its way, and each of its corners takes the UV of the nearest face of that chart. A corner
    shared by triangles on two charts becomes a vertex on each."""
    p = far.positions @ move[:3, :3].T + move[:3, 3]
    tri = far.indices.astype(np.int64)
    zt = zero.indices.astype(np.int64)
    za, zb, zc = zero.positions[zt[:, 0]], zero.positions[zt[:, 1]], zero.positions[zt[:, 2]]
    zn = np.cross(zb - za, zc - za)
    zn /= np.maximum(np.linalg.norm(zn, axis=1, keepdims=True), 1e-300)
    fn = np.cross(p[tri[:, 1]] - p[tri[:, 0]], p[tri[:, 2]] - p[tri[:, 0]])
    fn /= np.maximum(np.linalg.norm(fn, axis=1, keepdims=True), 1e-300)
    key: dict[tuple[int, int], int] = {}
    source, uvs, faces = [], [], []
    for t, corners in enumerate(tri):
        facing = (zn @ fn[t]) > 0.5
        if not facing.any():
            facing[:] = True
        middle = p[corners].mean(axis=0)
        d = _closest(middle, za, zb, zc)
        d[~facing] = np.inf
        chart = int(chart_of[int(np.argmin(d))])
        mine = np.flatnonzero(chart_of == chart)
        row = []
        for v in corners:
            k = (int(v), chart)
            if k not in key:
                near = mine[int(np.argmin(_closest(p[v], za[mine], zb[mine], zc[mine])))]
                i = zt[near]
                uv = _laid(p[v], *zero.positions[i], *zero.uv0[i])
                # Keep the local scale of a coarser face spanning several source triangles.
                # If extrapolation would consume the image margin, take the closest point
                # of the same chart. Never wrap a texel to the opposite edge of the atlas.
                margin = PADDING / size
                if np.any(uv < margin) or np.any(uv > 1 - margin):
                    uv = _on_chart(uv, zero.uv0[zt[mine]], size)
                key[k] = len(source)
                source.append(int(v))
                uvs.append(np.round(uv / STEP) * STEP)
            row.append(key[k])
        faces.append(row)
    source_a = np.asarray(source, dtype=np.int64)
    return _remapped(far, source_a, np.asarray(uvs, dtype=np.float64).reshape(-1, 2),
                     np.asarray(faces, dtype=np.int64).reshape(-1, 3))


def shared_texture_warnings(record) -> list[str]:
    """A material with a texture laid on parts in two images, or in an image and outside it: its texture is drawn
    on both, so the two overlap in it. mesh() parts that keep their own UVs are left to their author."""
    from greenware.measure.uvs import _names

    where: dict[str, set] = {}  # each textured material: the images its parts are in (None: not unwrapped)
    outside_groups: dict[str, set[str]] = {}
    laid = {i: k for k, u in enumerate(record.unwrap or []) for i in unwrapped_parts(record, u)}
    textured = {name for name, m in (record.materials or {}).items()
                if m.base_map or m.mr_map or m.normal_map or m.occlusion_map}
    for p in record.parts:
        if p.material in textured and (p.id in laid or not own_uvs(p.shape)):
            role = p.material if not p.region else f"{p.material}.{p.region}"
            where.setdefault(role, set()).add(laid.get(p.id))
            if p.id not in laid:
                outside_groups.setdefault(role, set()).add(p.group)
    out = []
    for name, images in sorted(where.items()):
        if len(images) > 1:
            groups = sorted(outside_groups.get(name, ()))
            places = "two images" if None not in images else "an unwrapped image and on parts outside it"
            outside = f" ({_names(groups)})" if groups else ""
            out.append(f"material {name}'s texture is laid on parts in {places}{outside}, so they overlap in the "
                       "texture: unwrap them together, or give them another material")
    return out
