"""Visual comparison of local render pairs, independent of their renderer and source asset."""
from __future__ import annotations

from pydantic import BaseModel, ConfigDict, Field, PrivateAttr, ValidationError

from greenware.errors import GreenwareError
from greenware.ops.paths import shown
from greenware.ops.table import operation


class ViewComparison(BaseModel):
    pictures: list[str]
    report: str
    opencv: str
    views: dict[str, dict]
    _image_bytes: tuple[bytes, ...] = PrivateAttr(default=())

    def text(self):
        rows = []
        for name, item in self.views.items():
            outline = (f"   silhouette IoU {item['silhouette_iou']}" if item["silhouette_iou"] is not None else "")
            rows.append(f"{name}   {item['changed_px']} changed pixels{outline}")
        return "\n".join([*rows, *self.pictures, self.report])


class _Settings(BaseModel):
    matte: list[int] | None = Field(None, min_length=3, max_length=3)
    model_config = ConfigDict(extra="forbid", strict=True, allow_inf_nan=False)
    frame: bool | None = None
    sensor_shift: list[int] | None = Field(None, min_length=2, max_length=2)
    background: list[int] | None = Field(None, min_length=3, max_length=3)
    masks: list[str] | None = Field(None, min_length=2, max_length=2)
    speckle: int = Field(0, ge=0)
    threshold: int = Field(18, ge=1, le=255)
    gain: float = Field(4., gt=0, le=255)
    tolerance: int = Field(12, ge=0, le=255)
    regions: dict[str, list[int]] = Field(default_factory=dict, max_length=16)


class _Pair(_Settings):
    before: str
    after: str


def _pair(name, spec, defaults):
    from PIL import Image

    from greenware.ops.library import _path

    if not isinstance(name, str) or not name.isprintable() or not name.strip() or len(name) > 64:
        raise ValueError("A view needs a short name")
    if not isinstance(spec, dict):
        raise ValueError("Each view needs before and after")
    pair = _Pair.model_validate({**defaults, **spec})
    if pair.frame is None:
        pair.frame = pair.background is None and pair.masks is None
    for path in (pair.before, pair.after, *(pair.masks or [])):
        file = _path(path)
        if not file.is_file():
            raise ValueError(f"Missing file for {name}")
        with Image.open(file, formats=("PNG", "JPEG", "WEBP", "BMP", "TIFF")) as image:
            if image.width * image.height > 16_777_216:
                raise ValueError(f"Image too large for {name}")
    return pair.model_dump(exclude_none=True)


@operation("compare_views", pictures=True)
def compare_views(out: str, *, before: str | None = None, after: str | None = None,
                  pairs: dict | None = None, options: dict | None = None) -> ViewComparison:
    """Compare matched renders with OpenCV. Save a heatmap, masks and local change crops per pair.

    Args:
        out: a new review folder.
        before: baseline image, such as a saved picture or engine frame.
        after: candidate at the same resolution and camera.
        pairs: instead of before and after, up to 16 named dicts with before, after and optional settings.
        options: shared settings. Full frame by default. For silhouettes use frame=False for alpha, background
            as RGB or masks as two image paths. Use matte as RGB to composite transparent colour before
            comparison. Give regions as named [x,y,width,height] crops. In full-frame mode use
            sensor_shift=[dx,dy] for a known integer sensor offset and RGB reprojection residuals. See
            discover(ids=['api:compare_views']) for colour thresholds and the vision extra.
    """
    from PIL import Image

    from greenware.measure.vision import _opencv, review_pairs
    from greenware.ops.library import _new, _path, _writing

    try:
        cv = _opencv()
    except ImportError:
        raise GreenwareError("BAD_ARGUMENT", "The OpenCV comparison engine is unavailable.",
                             "Install greenware[vision] into this environment and restart the server.") from None
    try:
        if pairs is None and before is not None and after is not None:
            pairs = {"pair": {"before": str(before), "after": str(after)}}
        elif before is not None or after is not None or not pairs or len(pairs) > 16:
            raise ValueError("Choose a pair or named pairs")
        settings = _Settings.model_validate(options or {}).model_dump(exclude_unset=True)
        views = {name: _pair(name, spec, settings) for name, spec in pairs.items()}
        dest = _path(out)
        with _writing(), _new(dest) as stage:
            reports = review_pairs(views, stage)
            overview = (stage / "overview.png").read_bytes()
    except (ValueError, TypeError, OverflowError, OSError, Image.DecompressionBombError, cv.error) as exc:
        issue = ("invalid " + ".".join(map(str, exc.errors()[0]["loc"])) if isinstance(exc, ValidationError)
                 else str(exc)[:120] if type(exc) is ValueError else type(exc).__name__)
        raise GreenwareError("BAD_ARGUMENT", f"Could not compare views ({issue}).",
                             "Supply before and after or 1 to 16 named pairs. Use equally sized local images "
                             "up to 16 megapixels each. See discover(ids=['api:compare_views']).") from None
    keys = ("folder", "segmentation", "changed_px", "union_px", "silhouette_iou", "edge_p95_px", "mean_rgb_max_delta")
    result = ViewComparison(pictures=[shown(dest / "overview.png")], report=shown(dest / "views.json"),
                            opencv=cv.__version__, views={name: {k: r[k] for k in keys} for name, r in reports.items()})
    for name, report in reports.items():
        if "sensor_shift" in report:
            result.views[name].update({k: report[k] for k in ("box", "sensor_shift", "residual", "regions")})
    result._image_bytes = (overview,)
    return result
