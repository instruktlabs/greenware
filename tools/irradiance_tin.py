"""Estimate lighting from known paint on a multiview cylinder using only CPU."""
import argparse
import json
from pathlib import Path

import numpy as np

from greenware.measure.delight import fuse_diffuse
from greenware.measure.irradiance import fit_irradiance

# The original test renderer lives beside this script.
import delight_tin as tin


def run(out):
    paint, rough = tin.material()
    y, x = np.indices(rough.shape)
    theta = ((x+.5)*2/tin.W-1)*tin.EXTENT
    normals = np.stack([np.sin(theta), np.zeros_like(theta), np.cos(theta)], axis=-1)
    # These two known cream stripes span many directions around the can.
    # The central print is reserved and never used to calibrate the lamps.
    patches = ((y >= 14) & (y <= 18)) | ((y >= tin.H-19) & (y <= tin.H-15))
    reserved = (y >= 20) & (y < tin.H-20)
    frames, predicted, confidence, details = [], [], [], []
    for i, shot in enumerate(tin.CALIBRATION):
        # The rendering helper also offers analytic responses. Ignore them.
        rgb, _, _, weight, _ = tin.observation(paint, rough, shot, i, 3)
        fit = fit_irradiance(normals[patches], rgb[patches], paint[patches], confidence=weight[patches])
        estimate = fit.predict(normals[0])
        frames.append(rgb)
        predicted.append(np.broadcast_to(estimate, paint.shape))
        confidence.append(weight)
        details.append(dict(camera_lamp_deg=shot, fit=fit.diagnostics,
                            off_cylinder_leverage=float(fit.leverage([[0., 1., 0.]])[0])))
    frames = np.stack(frames)
    gain = np.stack(predicted)
    trust = np.stack(confidence)
    result = fuse_diffuse(frames, gain, confidence=trust)
    valid = reserved & (result.confidence > 0)
    raw = (frames*trust[..., None]).sum(axis=0)/trust.sum(axis=0)[..., None]
    # Fair flat correction baseline uses the same known calibration stripes.
    flat = []
    for rgb, w in zip(frames, trust):
        fit = fit_irradiance(normals[patches], rgb[patches], paint[patches],
                             confidence=w[patches], degree=0)
        flat.append(np.broadcast_to(fit.coefficients[0], paint.shape))
    flat = np.stack(flat)
    constant = (frames*flat*trust[..., None]).sum(axis=0)/(flat**2*trust[..., None]).sum(axis=0)
    ls = (frames*gain*trust[..., None]).sum(axis=0)/(gain**2*trust[..., None]).sum(axis=0)
    maps = {"raw": raw, "flat gain": constant, "directional LS": ls, "directional robust": result.albedo}
    scores = {k: dict(diffuse=tin.metrics(a, paint, valid), relit=[]) for k, a in maps.items()}
    strips = [[tin.tile("Authored", tin.encode(paint*valid[..., None]))] +
              [tin.tile(k, tin.encode(a*valid[..., None])) for k, a in maps.items()]]
    # New angles and lamps first enter here. Reuse the same held-out geometry
    # and roughness for every method so the measured difference is diffuse.
    sy, sx = np.indices((tin.H, 2*tin.R+1))
    for i, shot in enumerate(tin.RESERVED):
        angle = np.arcsin((sx-tin.R)/tin.R)+np.radians(shot[0])
        u = (angle/tin.EXTENT+1)*tin.W/2-.5
        white, gloss = tin.response(angle, tin.remap(rough, u, sy), shot,
                                    np.array([.09, .09, .09]), np.array([.68, .83, .99]))
        visible = (u >= 0) & (u <= tin.W-1) & (tin.remap(valid.astype(np.float32), u, sy) > .999)
        truth = tin.remap(paint, u, sy)*white+gloss
        row = [tin.tile(f"Lamp {i+1}", tin.encode(truth*visible[..., None]))]
        for name, a in maps.items():
            pred = tin.remap(a, u, sy)*white+gloss
            scores[name]["relit"].append(dict(**tin.metrics(pred, truth, visible), pixels=int(visible.sum())))
            row.append(tin.tile(name, tin.encode(pred*visible[..., None])))
        strips.append(row)
    report = dict(calibration=details, reserved_shots=tin.RESERVED, fusion=result.diagnostics,
                  support=float(valid.sum()/reserved.sum()), scores=scores)
    out.mkdir(parents=True, exist_ok=False)
    tin.write(out/"review.png", np.vstack([np.hstack(row) for row in strips]))
    (out/"report.json").write_text(json.dumps(report, indent=2, allow_nan=False)+"\n", encoding="utf8")
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("out", type=Path)
    results = run(parser.parse_args().out)
    print("Coverage", results["support"])
    print(json.dumps(results["scores"], indent=2))
