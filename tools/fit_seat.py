"""Recover a local dent from two sets of calibrated, synthetic pixel matches."""

from __future__ import annotations
import argparse
from hashlib import sha256
import json
from pathlib import Path

import numpy as np

import greenware as gw
from greenware.measure.patch import PatchSamples
from greenware.measure.picking import pick_surface
from greenware.measure.sculpt import edit_surface
from greenware.view.camera import axes, project

PROGRAM = Path(__file__).with_name("seat.gw.py")


def camera(eye, label, target=0.457, fov=29):
    return dict(
        eye=eye, target=[0, 0, target], up=[0, 0, 1], fov_deg=fov, size=[720, 720], label=label
    )


TRAIN = [camera([-0.515, -0.615, 1.005], "Left"), camera([0.675, -0.38, 1.034], "Right")]
RESERVED = camera([0.292, 0.593, 1.134], "Rear", fov=30)
PRODUCT = camera([0.309, -1.21, 0.942], "Overall", target=0.25, fov=27)


def write(path, data):
    path.write_text(json.dumps(data, indent=2, allow_nan=False) + "\n", encoding="utf8")


def require(ok, reason):
    if not ok:
        raise ValueError(reason)


def build(out, params):
    result = gw.build(program=str(PROGRAM), params=params, out=str(out), pictures=False)
    bundle = Path(result.bundle)
    glb = bundle / result.levels[0].file
    parts = gw.read(result.bundle).parts
    (pad,) = [a for a in parts if a.group == "cushion"]
    require(glb.is_file(), "Missing level-zero GLB")
    return glb, parts, pad


def norm(v):
    return np.linalg.norm(v, axis=-1)


def rms(x):
    return float(np.sqrt(np.mean(np.square(x))))


def optics(view):
    right, up, back = axes(view["eye"], view["target"], view["up"])
    focal = 0.5 * view["size"][1] / np.tan(np.deg2rad(0.5 * view["fov_deg"]))
    return np.stack([right, -up, -back]), focal


def screen(view, points):
    frame, f = optics(view)
    xyz = (points - view["eye"]) @ frame.T
    require(xyz[:, 2].min() > 0, "The mesh crosses the eye plane")
    xyz[:, :2] = xyz[:, :2] / xyz[:, 2:] * f + np.array(view["size"]) * 0.5
    np.testing.assert_allclose(xyz[0], project(view, points[0]), atol=1e-8)
    return xyz


def projected(pad, view):
    return screen(view, pad.positions)


def mask(p):
    # The rolled edge, skirt, bottom and stitched border remain fixed.
    return (p[:, 2] < 0.46) | (norm(p[:, :2]) >= 0.168)


def samples(hit, keep):
    return PatchSamples(hit.vertices[keep], hit.weights[keep], hit.covered[keep])


def observations(pad, ref, view, step):
    """Create pixel annotations. Only this synthetic annotator knows the reference."""
    xs, ys = [np.arange(step // 2, n, step) + 0.5 for n in view["size"]]
    q = np.stack(np.meshgrid(xs, ys), axis=-1).reshape(-1, 2)
    h = pick_surface(projected(pad, view), pad.indices, q)
    xyz = h.interpolate(pad.positions)
    select = (
        h.covered
        & (xyz[:, 2] > 0.46)
        & (norm(xyz[:, :2]) < 0.157)
        & (h.weights.min(axis=1) > 0.024)
    )
    q = q[select]
    target = screen(view, samples(h, select).interpolate(ref.positions))
    # A deformed point may now be hidden behind a different face.
    hit = pick_surface(projected(ref, view), ref.indices, target[:, :2])
    ok = hit.covered & (np.abs(hit.depth - target[:, 2]) < 1e-6)
    # The fit gets a source pixel and a target pixel only. Each is a pixel center.
    return dict(camera=view, xy=q[ok].tolist(), target=(np.floor(target[ok, :2]) + 0.5).tolist())


def fit(pad, annotations):
    """Solve in metres. No target geometry or second-stage depth is available."""
    groups = []
    for row in annotations:
        view, q, t = row["camera"], np.asarray(row["xy"]), np.asarray(row["target"])
        hit = pick_surface(projected(pad, view), pad.indices, q)
        require(hit.covered.all() and hit.weights.min() > 0.02, "Missing or corner handle")
        frame, f = optics(view)
        # Exact pinhole ray constraints. The target depth cancels. Normalize
        # the equations so both the unknowns and their residuals are metric.
        uv = (t - 0.5 * np.array(view["size"])) / f
        a = frame[:2] - uv[:, :, None] * frame[2]
        b = (t - q) * hit.depth[:, None] / f
        scale = norm(a)
        groups.append((hit.vertices, hit.weights, hit.covered, a / scale[:, :, None], b / scale))
    ids, w, ok, rows, offsets = (np.concatenate(column) for column in zip(*groups))
    p = pad.positions
    return edit_surface(
        p,
        pad.indices,
        PatchSamples(ids, w, ok),
        offsets,
        directions=rows,
        pinned=mask(p),
        radius=0.044,
        strength=192,
    )


def quantize(pad, edit):
    top = pad.values["panel"] > 0.5
    count = int(top.sum())
    require(top[:count].all(), "Unexpected seat topology")
    return dict(edits_um=np.rint(edit.displacement[:count] * 1e6).astype(int).tolist())


def read_rgb(path):
    from PIL import Image

    with Image.open(path) as im:
        return np.array(im.convert("RGB"))


def owner(folder, record, side, view):
    from PIL import Image

    ids = record["metadata"][side]["owners"]
    (key,) = [int(k) for k, v in ids.items() if v["material_name"] == "twill"]
    with Image.open(folder / side / (view + "-ids.png")) as im:
        return np.array(im) == key


def pair(folder, cameras, trial, target, annotations):
    from greenware.measure.studio import capture_static

    path = capture_static(trial, folder, reference=target, cameras=cameras, studio={"peaks": 2})
    data = json.loads(path.read_text(encoding="utf8"))
    for i, (row, calibration) in enumerate(zip(data["views"], [*TRAIN, RESERVED], strict=True)):
        camera = row["metadata"]["author_camera"]
        require(
            all(
                camera.get(k) == calibration[k] for k in ("eye", "target", "up", "size", "fov_deg")
            ),
            "Unexpected studio camera",
        )
        name = row["name"]
        if i == 2:
            row["split"] = "holdout"
        elif annotations:
            # Reject a training pixel that hit another object in the raster pass.
            for role, key in (("before", "target"), ("after", "xy")):
                x, y = np.asarray(annotations[i][key]).astype(int).T
                require(
                    owner(folder, data, role, name)[y, x].all(), "Check training sample visibility"
                )
    # The stock replay labels saved lenses as training by default. Keep the
    # untouched receipt and make a second manifest with the evaluation split.
    declared = folder / "split.json"
    write(declared, data)
    inspection = gw.qa_run(manifest=str(declared), out=str(folder.parent / ("qa-" + folder.name)))
    require(inspection.splits["holdout"]["count"] == 1, "Missing reserved view")
    aperture = owner(folder, data, "before", "saved-3")
    a, b = [read_rgb(folder / side / "saved-3.png") for side in ("before", "after")]
    err = np.abs(b.astype(float) - a)[aperture]
    return dict(
        twillPixels=int(aperture.sum()),
        meanRGBError=float(err.mean()),
        rgbRms=rms(err),
        over12=int((err.max(1) > 12).sum()),
        device=row["metadata"]["renderer"]["device"],
    )


def review(out, blank, target, final, annotations):
    # Use the exact three numeric author cameras for the QA studio.
    lenses = gw.picture(bundle=str(final.parent), views=[*TRAIN, RESERVED], name="lenses")
    gw.picture(bundle=str(final.parent), views=[PRODUCT], each=True, name="product")
    cameras = Path(lenses.cameras)
    a = pair(out / "start", cameras, blank, target, annotations)
    b = pair(out / "result", cameras, final, target, None)
    # Clip planes may adapt to the union of the compared bounds. Quantify
    # any pixel drift on the unchanged reference under both pairs.
    refs = [read_rgb(out / tag / "before/saved-3.png").astype(float) for tag in ("start", "result")]
    require(
        a["device"] == b["device"] and a["twillPixels"] == b["twillPixels"], "Mismatched studio"
    )
    drift = rms(refs[0] - refs[1])
    require(drift < 1, "Inspect reference drift")
    require(b["rgbRms"] < a["rgbRms"] and b["over12"] < a["over12"], "Inspect image error")
    return dict(original=a, fitted=b, referenceRms=drift)


def sheet(out, metrics, annotations):
    """Lay out direct studio renders, material picks and same-scale RGB residuals."""
    from PIL import Image, ImageDraw, ImageFont

    bg = "#111C24"
    fg = "#F2EFE8"
    dim = "#ACBDCA"
    gold = "#FFC165"
    mint = "#80ECD0"
    board = Image.new("RGB", (1668, 1390), bg)
    draw = ImageDraw.Draw(board)

    def text(x, y, s, size=22, color=fg):
        draw.text((x, y), s, font=ImageFont.load_default(size=size), fill=color, anchor="lt")

    def panel(arr, x, y, rect, h):
        item = Image.fromarray(arr).crop(rect).resize((520, h), Image.Resampling.LANCZOS)
        board.paste(item, (x, y))

    def panel_text(x, title, content):
        text(x, 544, title, 22, dim)
        text(x, 580, content, 34, mint)

    xs = [32, 574, 1116]
    text(32, 26, "Upholstery from two calibrated views", 43)
    text(1116, 40, "GREENWARE    /    LOCAL SURFACE FIT", 22, mint)
    text(32, 109, "Fitted stool", 26)
    panel(read_rgb(out / "fitted/seat/pictures/product.1.png"), 32, 156, (0, 0, 720, 720), 520)
    for i, row in enumerate(annotations):
        x = xs[i + 1]
        text(x, 109, f"{row['camera']['label']} view    /    {len(row['xy'])} samples", 26)
        image = Image.fromarray(read_rgb(out / f"start/after/saved-{i + 1}.png"))
        guide = ImageDraw.Draw(image)
        for a, b in zip(row["xy"], row["target"], strict=True):
            guide.line([tuple(a), tuple(b)], gold, width=2)
            guide.circle(tuple(a), 3, fill="#EFEEE0")
            if norm(np.subtract(b, a)) >= 3:
                guide.circle(tuple(b), 3, fill=gold)
        panel(np.asarray(image), x, 156, (30, 165, 690, 584), 330)
    text(
        xs[1],
        501,
        "White dots mark the original surface. Gold lines lead to target pixels.",
        21,
        dim,
    )
    m, h = metrics["mesh"], metrics["holdout"]
    panel_text(
        xs[1], "Free surface RMS error", f"{m['startRmsMM']:.2f}  to  {m['fittedRmsMM']:.2f} mm"
    )
    panel_text(
        xs[2],
        "Rear reprojection RMS error",
        f"{h['originalRmsPx']:.2f}  to  {h['fittedRmsPx']:.2f} px",
    )
    text(
        xs[1],
        643,
        "Rolled border and frame stayed fixed. The rear camera was reserved for evaluation.",
        22,
    )
    text(32, 723, "Unseen rear view", 31, mint)
    text(1116, 729, f"{h['samples']:,} fresh material points", 23, dim)
    for x, (title, name) in zip(
        xs,
        [("Original", "start/after"), ("Reference", "result/before"), ("Fitted", "result/after")],
    ):
        text(x, 796, title, 24)
        panel(read_rgb(out / name / "saved-3.png"), x, 839, (30, 132, 690, 569), 344)
    for x, folder, key in [(xs[0], "start", "original"), (xs[2], "result", "fitted")]:
        a, b = [
            read_rgb(out / folder / side / "saved-3.png").astype(float)
            for side in ("before", "after")
        ]
        heat = np.clip(8 * abs(a - b), 0, 255).astype(np.uint8)
        panel(heat, x, 1197, (100, 226, 620, 356), 130)
        n = metrics["studio"][key]["over12"]
        text(x, 1345, f"{n:,} cushion pixels over threshold", 21, dim)
    text(xs[1], 1211, "Absolute RGB difference", 25)
    text(xs[1], 1256, "8x gain on the same center strip", 21, dim)
    text(xs[1], 1296, "Threshold    /    Any channel above 12 of 255", 20, dim)
    board.save(out / "comparison.png")


def check_pair(first, other):
    static = 0
    for a, b in zip(first, other, strict=True):
        require((a.group, a.material) == (b.group, b.material), "Part changed")
        np.testing.assert_array_equal(a.indices, b.indices)
        np.testing.assert_array_equal(a.uv0, b.uv0)
        if a.group != "cushion":
            np.testing.assert_array_equal(a.positions, b.positions)
            np.testing.assert_array_equal(a.normals, b.normals)
            static += len(a.positions)
    return static


def measure_mesh(pad, other):
    p, x, f = pad.positions, other.positions, pad.indices
    fixed = mask(p)
    np.testing.assert_array_equal(x[fixed], p[fixed])

    def normal(a):
        return np.cross(a[f[:, 1]] - a[f[:, 0]], a[f[:, 2]] - a[f[:, 0]])

    old, new = normal(p), normal(x)
    require(((old * new).sum(1) > 0).all(), "Folded triangles")
    # A positive projected area over the entire unchanged disc boundary
    # preserves a single-valued top chart. Check bottom clearance separately.
    surface = (pad.values["panel"][f] > 0.5).all(1)
    require((new[surface, 2] > 0).all() and x[~fixed, 2].min() > 0.42, "Inspect seat crossings")
    return dict(
        minAreaScale=float(min(norm(new) / norm(old))),
        minTopHeightMM=float(x[~fixed, 2].min() * 1e3),
        peakDisplacementMM=float(norm(p - x).max() * 1e3),
    )


def compare(pad, ref, adjusted, edit):
    p, r, f = pad.positions, ref.positions, adjusted.positions
    free = ~mask(p)
    original = norm(p - r)[free] * 1000
    revised = norm(f - r)[free] * 1000
    rounding = float(norm(f - edit.positions).max() * 1000)
    require(rounding < 0.001 and rms(revised) < 0.2 * rms(original), "Unexpected mesh error")
    return dict(
        vertices=len(p),
        movable=int(free.sum()),
        fixed=int((~free).sum()),
        startRmsMM=rms(original),
        fittedRmsMM=rms(revised),
        peakErrorMM=float(max(revised)),
        rebuildErrorMM=rounding,
        handleRmsMM=rms(norm(edit.residuals) * 1000),
        reference=measure_mesh(pad, ref),
        fitted=measure_mesh(pad, adjusted),
    )


def audit_third(pad, ref, new):
    # The independent view is only read after the replacement GLB is built.
    # Screen-space residuals use fresh, subpixel-accurate material points.
    q = np.array(observations(pad, ref, RESERVED, 6)["xy"])
    h = pick_surface(projected(pad, RESERVED), pad.indices, q)
    desired = screen(RESERVED, h.interpolate(ref.positions))
    predicted = screen(RESERVED, h.interpolate(new.positions))
    confirm = pick_surface(projected(new, RESERVED), new.indices, predicted[:, :2])
    visible = confirm.covered & (abs(confirm.depth - predicted[:, 2]) < 1e-6)
    before = norm(q - desired[:, :2])
    after = norm(predicted[:, :2] - desired[:, :2])
    require(
        len(q) > 1000 and rms(after) < 0.25 * rms(before), "Held-out projection did not improve"
    )
    return dict(
        camera=RESERVED,
        samples=len(q),
        occludedInFit=int((~visible).sum()),
        originalRmsPx=rms(before),
        fittedRmsPx=rms(after),
        p95Px=float(np.quantile(after, 0.95)),
    )


def run(out, geometry_only):
    out.mkdir(parents=True)
    blank, original, pad = build(out / "original", {})
    target, expected, ref = build(out / "reference", {"impression": 1.0})
    hard = check_pair(original, expected)
    observations_path = out / "observations.json"
    write(observations_path, [observations(pad, ref, v, 27) for v in TRAIN])
    annotations = json.loads(observations_path.read_text(encoding="utf8"))
    edit = fit(pad, annotations)
    params = quantize(pad, edit)
    write(out / "edit.json", params)
    final, parts, obj = build(out / "fitted", params)
    check_pair(original, parts)
    # Post-fit controls. Keep parameters fixed and compare single-camera
    # solutions before quantization, without publishing extra assets.
    free = ~mask(pad.positions)
    singles = {}
    for row in annotations:
        single = fit(pad, [row])
        singles[row["camera"]["label"]] = rms(norm(single.positions - ref.positions)[free] * 1e3)
    report = dict(
        immutableVertices=hard,
        singleViewRmsMM=singles,
        glbSha256={
            p.relative_to(out.resolve()).as_posix(): sha256(p.read_bytes()).hexdigest()
            for p in map(Path.resolve, [blank, target, final])
        },
        observations=[len(a["xy"]) for a in annotations],
        mesh=compare(pad, ref, obj, edit),
        holdout=audit_third(pad, ref, obj),
    )
    write(out / "metrics.json", report)
    if not geometry_only:
        report["studio"] = review(out, blank, target, final, annotations)
        write(out / "metrics.json", report)
        sheet(out, report, annotations)
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("out", type=Path, help="New local folder for all outputs")
    parser.add_argument(
        "--geometry-only", action="store_true", help="Skip WebGPU and OpenCV inspection"
    )
    args = parser.parse_args()
    result = run(args.out, args.geometry_only)
    print(json.dumps(result, indent=2))
