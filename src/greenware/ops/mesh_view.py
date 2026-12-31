"""Local wireframe inspection for raw mesh() inputs. Never executes program source."""
from __future__ import annotations

import json
from pathlib import Path

from pydantic import BaseModel

from greenware.errors import GreenwareError


class MeshView(BaseModel):
    findings: list[dict]
    notes: list[str]
    picture: str | None = None

    def text(self):
        lines = [f"{row['kind']}  triangle rows {row['rows']}" for row in self.findings]
        return "\n".join([*(lines or ["No reported defects in these checks."]), *self.notes,
                          *([self.picture] if self.picture else [])])


def _read(path):
    import numpy as np

    try:
        with Path(path).open("rb") as stream:
            raw = stream.read(2_000_001)
        if len(raw) > 2_000_000:
            raise ValueError("limit is 2 MB")
        data = json.loads(raw.decode("utf-8-sig"))
        positions = np.asarray(data["positions"], dtype=float)
        indices = np.asarray(data["indices"])
        if (positions.ndim != 2 or positions.shape[1] != 3 or not np.isfinite(positions).all()
                or not len(positions) or np.abs(positions).max() > 1e9):
            raise ValueError("expected finite XYZ positions in metres within +/-1e9")
        if (indices.ndim != 2 or indices.shape[1] != 3 or indices.dtype.kind not in "iu"
                or not 1 <= len(indices) <= 10000 or indices.min() < 0 or indices.max() >= len(positions)):
            raise ValueError("indices must contain 1 to 10000 valid zero-based triangle rows")
        if len(positions) < 3:
            raise ValueError("a mesh needs at least three positions")
        # Match the float32 program record before applying the draw-time tolerances.
        return positions.astype(np.float32).astype(np.float64), indices
    except (OSError, KeyError, TypeError, ValueError, OverflowError, RecursionError) as exc:
        raise GreenwareError("BAD_ARGUMENT", f"Cannot inspect mesh input. {exc}",
                             "Supply JSON with positions and indices from one mesh, using zero-based rows.") from None


def _wireframe(faces, findings):
    from PIL import Image, ImageDraw

    image = Image.new("RGB", (960, 408), (24, 29, 38))
    draw = ImageDraw.Draw(image)
    draw.text((18, 13), "MESH INPUT    /    highlighted rows in coral", fill="#DFE8F4")
    highlight = sorted({i for f in findings for i in f["rows"]})
    for i, (label, axes) in enumerate([("FRONT  XZ", (0, 2)), ("SIDE  YZ", (1, 2)), ("TOP  XY", (0, 1))]):
        x = 320 * i
        draw.rectangle((x + 8, 42, x + 311, 346), fill="#10151E")
        draw.text((x + 18, 52), label, fill="#ACC0D4")
        pairs = faces[:, :, axes]
        lo, hi = pairs.min(axis=(0, 1)), pairs.max(axis=(0, 1))
        scale = 252 / max(float(max(hi - lo)), 1e-12)
        screen = (pairs - (lo + hi) / 2) * [scale, -scale] + [x + 160, 206]
        for triangle in screen:
            draw.line([tuple(p) for p in triangle[[0, 1, 2, 0]]], fill="#56748A", width=1)
        for row in highlight:
            triangle = screen[row]
            draw.line([tuple(p) for p in triangle[[0, 1, 2, 0]]], fill="#FC7057", width=3)
            for px, py in triangle:
                draw.ellipse((px-3, py-3, px+3, py+3), fill="#FC7057")
    for i, f in enumerate(findings[:3]):
        draw.text((320*i + 16, 363), f"{f['kind']}   rows {f['rows']}", fill="#FFC0AD")
    return image


def mesh_view(path: str, out: str | None = None) -> MeshView:
    """Locate triangle rows in raw mesh data, even when a build fails. Never repairs the source.

    Args:
        path: JSON containing positions and indices for a single mesh in metres.
        out: optional new PNG file. The drawing shows all triangles, including hidden edges.
    """
    import numpy as np
    from greenware.draw.mesh_faults import edge_fault
    from greenware.measure.surface import Surface, self_crossings

    pos, idx = _read(path)
    faces = pos[idx]
    findings, notes = [], []
    area = np.linalg.norm(np.cross(faces[:, 1]-faces[:, 0], faces[:, 2]-faces[:, 0]), axis=1)
    flat = np.flatnonzero(area <= 1e-18)
    if len(flat):
        findings.append({"kind": "zero-area", "rows": flat[:4].tolist(), "count": len(flat)})
        notes.append("Crossings were not checked. Resolve zero-area triangles first.")
    else:
        _, inverse = np.unique(np.round(pos / 1e-9).astype(np.int64), axis=0, return_inverse=True)
        edge = edge_fault(inverse.ravel()[idx])
        if edge:
            kind, rows, _ = edge
            findings.append({"kind": kind, "rows": rows})
            if kind == "boundary":
                notes.append("A boundary is allowed for an open sheet. A Boolean operand must be closed.")
        check = self_crossings(Surface(faces, np.empty((0, 2))))
        if check and check["checked"]:
            findings += [{"kind": "crossing", "rows": spot["triangles"], "count": spot["pairs"]}
                         for spot in check["places"]]
            if more := check["place_count"] - len(check["places"]):
                notes.append(f"It crosses itself in {more:,} more separate places.")
        elif check:
            notes.append("Too many candidate overlaps. Crossings remain unverified.")
    result = MeshView(findings=findings, notes=notes)
    if out:
        if Path(out).suffix.lower() != ".png":
            result.notes.append("Choose a new .png path to draw the view.")
        else:
            try:
                image = _wireframe(faces, findings)
                with Path(out).open("xb") as stream:
                    image.save(stream, format="PNG")
                result.picture = str(out)
            except FileExistsError:
                result.notes.append("Output already exists. Choose a new .png path.")
            except OSError:
                result.notes.append("Cannot write the image. Choose a writable folder.")
    return result
