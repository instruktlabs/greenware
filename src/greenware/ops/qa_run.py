"""Review a local, versioned capture set exported by an engine or authoring tool."""
from __future__ import annotations

import json
from pathlib import Path
from typing import Annotated, Literal

from pydantic import BaseModel, ConfigDict, Field, PrivateAttr, ValidationError

from greenware.errors import GreenwareError
from greenware.ops.compare_views import _pair
from greenware.ops.paths import shown
from greenware.ops.table import operation


class Inspection(BaseModel):
    pictures: list[str]
    report: str
    review: str
    splits: dict[str, dict]
    warnings: list[str]
    sequences: int
    _image_bytes: tuple[bytes, ...] = PrivateAttr(default=())

    def text(self):
        lines = [f"{name}   {s['count']} pairs   {s['cameras']} cameras   {s['lights']} lights"
                 for name, s in self.splits.items()]
        for name, split in self.splits.items():
            features = split.get("features")
            if features:
                lines.append(f"{name}   {features['supported']}/{features['sites']} supported feature sites")
                for label, field in (("largest median shift", "largest_median_shift"),
                                     ("largest shape MAE", "largest_shape_mae")):
                    peak = features[field]
                    if peak:
                        lines.append(f"  {label} {peak['value_px']:z.2f} px   {peak['view']} / {peak['feature']}")
        return "\n".join([*lines, f"{self.sequences} motion comparisons", *self.warnings,
                           self.review, self.report, *self.pictures])


class _Strict(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True, allow_inf_nan=False)


_Point = Annotated[list[float], Field(min_length=2, max_length=2)]


class _Feature(_Strict):
    """One shared image-space search strip for a matched pair. See docs/qa.md."""
    guide: list[_Point] = Field(min_length=2, max_length=2048)
    feature: Literal["valley", "ridge", "rise", "fall"] = "valley"
    direction: _Point | list[_Point] | None = None
    radius: int = Field(8, ge=1, le=128)
    width: float = Field(2., ge=.25, le=128)
    min_contrast: float = Field(.06, ge=0, lt=1)
    min_fraction: float = Field(.5, ge=0, le=1)
    smoothness: float = Field(.018, ge=0, le=1e6)
    anchor: float = Field(.025, ge=0, le=1e6)


class _View(_Strict):
    name: str = Field(min_length=1, max_length=64)
    camera: str
    light: str
    pose: str
    split: Literal["train", "holdout"]
    before: str
    after: str
    masks: list[str] | None = Field(None, min_length=2, max_length=2)
    background: list[int] | None = None
    matte: list[int] | None = Field(None, min_length=3, max_length=3)
    alpha: bool = False
    regions: dict[str, list[int]] = Field(default_factory=dict, max_length=16)
    features: dict[str, _Feature] | None = Field(None, min_length=1, max_length=8)
    world_points: dict[str, list[float]] = Field(default_factory=dict, max_length=2048)
    anchors: dict[str, list[list[float]]] = Field(default_factory=dict, max_length=2048)
    threshold: int = Field(18, ge=1, le=255)
    gain: float = Field(4., gt=0, le=255)
    tolerance: int = Field(12, ge=0, le=255)
    speckle: int = Field(0, ge=0)
    ids: str | None = None
    labels: dict[str, str] = Field(default_factory=dict)
    depth: list[str] | None = Field(None, min_length=2, max_length=2)
    depth_scale: float = Field(1., gt=0)
    depth_threshold: float = Field(0., ge=0)
    normals: list[str] | None = Field(None, min_length=2, max_length=2)
    normal_degrees: float = Field(5., ge=0, le=180)
    sequence: str | None = None
    frame: int | None = Field(None, ge=0)
    fps: float | None = Field(None, gt=0)
    metadata: dict = Field(default_factory=dict)


class _Capture(_Strict):
    version: Literal["greenware.capture/1"] = Field(alias="schema")
    asset: str
    scene: str
    views: list[_View] = Field(min_length=1, max_length=256)
    fps: float | None = Field(None, gt=0)
    labels: dict[str, str] = Field(default_factory=dict)
    flip_ppd: float | None = Field(None, ge=1, le=250)
    recording: bool = False
    dense_flow: bool = False
    sparkles: int | None = Field(None, ge=1, le=255)
    telemetry: dict = Field(default_factory=dict)
    metadata: dict = Field(default_factory=dict)


def _distinct(entries):
    data = {}
    for key, value in entries:
        if key in data:
            raise ValueError("Duplicate JSON key")
        data[key] = value
    return data


def _validate(manifest):
    from PIL import Image

    from greenware.ops.library import _path

    if not manifest.is_file() or manifest.stat().st_size > 4*1024*1024:
        raise ValueError("Expected a local capture JSON file up to 4 MiB")
    data = json.loads(manifest.read_text(encoding="utf-8-sig"), object_pairs_hook=_distinct)
    capture = _Capture.model_validate(data)
    json.dumps(data, allow_nan=False)
    root = manifest.parent

    def local(file):
        path = Path(file)
        if not file.strip() or path.anchor or ".." in path.parts or ":" in file or file.startswith(("/", "\\")):
            raise ValueError("Capture paths must be relative to the manifest folder")
        resolved = _path(root / path)
        if not resolved.is_relative_to(root) or not resolved.is_file():
            raise ValueError("Missing local capture image")
        return str(resolved)

    # Path search work scales quadratically with strip width. Bound it before rendering.
    guides = [f for v in capture.views for f in (v.features or {}).values()]
    if (len(guides) > 256 or sum(len(f.guide) for f in guides) > 32768
            or sum(len(f.guide)*(2*f.radius+1)**2 for f in guides) > 32_000_000):
        raise ValueError("Reduce feature guides, sites or search radius. See docs/qa.md")
    pairs = {}
    for v in capture.views:
        names = [capture.asset, capture.scene, v.camera, v.light, v.pose, *v.regions, *v.labels.values(), *v.anchors, *v.world_points]
        names.extend(v.features or {})
        if v.features:
            names.append(v.name)
        if v.sequence is not None:
            names.append(v.sequence)
        if any(not x.strip() or not x.isprintable() or len(x) > 128 for x in names):
            raise ValueError("Expected printable labels up to 128 characters")
        if any(len(point) != 3 for point in v.world_points.values()):
            raise ValueError("World points require triples in metres")
        if "full" in v.regions:
            raise ValueError("The region name full is reserved for the whole frame")
        if any(len(points) != 3 or any(len(p) != 2 for p in points) for points in v.anchors.values()):
            raise ValueError("Each anchor needs reference, baseline and candidate XY pairs")
        if v.name in pairs:
            raise ValueError("View names must be unique")
        if v.sequence is not None:
            if v.frame is None or not (v.fps or capture.fps):
                raise ValueError("Each sequence sample needs a frame number and fps")
        elif v.frame is not None:
            raise ValueError("A replay frame needs a sequence name")
        settings = v.model_dump(include={"background", "matte", "regions", "threshold", "gain", "tolerance", "speckle"},
                                exclude_none=True)
        if v.alpha:
            if v.background is not None or v.masks is not None:
                raise ValueError("Choose one of alpha, background or masks")
            settings["frame"] = False
        if v.masks:
            settings["masks"] = [local(f) for f in v.masks]
        settings.update(before=local(v.before), after=local(v.after))
        pairs[v.name] = _pair(v.name, settings, {})
        for name in ([v.ids] if v.ids is not None else []) + (v.depth or []) + (v.normals or []):
            with Image.open(local(name), formats=("PNG",)) as image:
                if image.width*image.height > 16_777_216:
                    raise ValueError("Geometry buffers must be PNG images up to 16 megapixels")
    return capture, pairs


@operation("qa_run", pictures=True)
def qa_run(manifest: str | None = None, out: str | None = None, *, asset: str | None = None,
           reference: str | None = None, scene: str | None = None, cameras: str | None = None,
           holdout: bool = False, studio: dict | None = None, sparkles: int | None = None) -> Inspection:
    """Review paired engine captures or render a standalone GLB under matched cameras.

    Args:
        manifest: greenware.capture/1 JSON with paired renders under its folder. A view's optional features
            map names to pixel guides for seam, ridge and edge displacement with support and IDs. See docs/qa.md.
        out: required new destination for the report, contact sheet, crops and interactive local review.
        asset: standalone opaque GLB to render in place of an existing capture manifest.
        reference: GLB baseline for asset. Omit for a clay versus authored material study.
        scene: studio camera preset for asset. Choose product, portrait or architecture.
        cameras: reuse a picture cameras file instead of a studio preset. Applies the numeric lens only.
        holdout: include the preset's reserved camera after freezing the asset.
        sparkles: opt in to bright point and streak checks at this local luma threshold (1 to 255).
            Start at 40. Matched sequences also check both neighbouring frames using sparse flow.
        studio: focus node and height in metres, optional omit_materials and bind. For surface IDs, triangles and
            UVs supply picks by camera name as lists of pixel [x,y] or peaks from 0 to 8 for residuals.
            Portrait enables a neutral bind study on compatible skins. No animation or game effects are played.
    """
    from PIL import Image

    from greenware.measure.capture import inspect_capture
    from greenware.measure.vision import _opencv
    from greenware.ops.library import _new, _path, _writing

    try:
        cv = _opencv()
    except ImportError:
        raise GreenwareError("BAD_ARGUMENT", "The OpenCV inspection engine is unavailable.",
                             "Install greenware[vision] in this environment and restart the server.") from None
    try:
        if not out or (manifest is None) == (asset is None):
            raise ValueError("Supply out and either manifest or asset")
        if manifest is not None and (any(k is not None for k in (reference, cameras, scene, studio)) or holdout):
            raise ValueError("Reference, cameras, scene and holdout are for a standalone asset only")
        dest = _path(out)
        with _writing(), _new(dest) as stage:
            if asset is not None:
                from greenware.measure.studio import capture_static

                path = capture_static(_path(asset), stage / "capture", scene=scene, holdout=holdout,
                                      reference=None if reference is None else _path(reference),
                                      cameras=None if cameras is None else _path(cameras), studio=studio)
            else:
                path = _path(manifest)
            capture, pairs = _validate(path)
            if sparkles is not None:
                if type(sparkles) is not int or not 1 <= sparkles <= 255:
                    raise ValueError("Choose a sparkle threshold from 1 to 255")
                capture = capture.model_copy(update={"sparkles": sparkles})
            report = inspect_capture(capture, pairs, path.parent, stage)
            overview = (stage / "overview.png").read_bytes()
    except (TypeError, ValueError, OverflowError, OSError, RecursionError, Image.DecompressionBombError, cv.error) as exc:
        issue = ("invalid " + ".".join(map(str, exc.errors()[0]["loc"])) if isinstance(exc, ValidationError)
                 else str(exc)[:140] if type(exc) is ValueError else type(exc).__name__)
        raise GreenwareError("BAD_ARGUMENT", f"Could not inspect captures ({issue}).",
                             "Use a greenware.capture/1 manifest or a static local asset. See docs/qa.md.") from None
    result = Inspection(pictures=[shown(dest / "overview.png")], report=shown(dest / "qa.json"),
                        review=shown(dest / "index.html"), splits=report["splits"],
                        warnings=report["warnings"], sequences=len(report["sequences"]))
    result._image_bytes = (overview,)
    return result
