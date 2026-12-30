"""Fuse calibrated, co-registered linear observations into diffuse reflectance.

The caller supplies visibility and white diffuse response. Lighting, normals,
exposure and specular roughness cannot all be identified from RGB alone.
"""
from dataclasses import dataclass
from numbers import Real

import numpy as np


@dataclass(frozen=True)
class DiffuseFusion:
    """Only use albedo where confidence is positive. Values are linear RGB."""

    albedo: np.ndarray
    confidence: np.ndarray
    inliers: np.ndarray
    residual: np.ndarray
    diagnostics: dict


def _count(value):
    return isinstance(value, (int, np.integer)) and not isinstance(value, bool) and value > 0


def _positive(value):
    return isinstance(value, Real) and not isinstance(value, bool) and np.isfinite(value) and value > 0


def _median(samples, confidence):
    # Robust seed per channel. Ignore hidden observations and very weak masks.
    order = np.argsort(samples, axis=0)
    mass = np.take_along_axis(confidence[..., None], order, axis=0)
    cumulative = np.cumsum(mass, axis=0)
    rank = np.argmax(cumulative >= .5*cumulative[-1], axis=0)
    choice = np.take_along_axis(order, rank[None], axis=0)
    return np.take_along_axis(samples, choice, axis=0)[0]


def fuse_diffuse(rgb, gain, *, confidence=None, specular=None, clip=1., floor=.08,
                 tolerance=.04, min_views=3, chunk=4096):
    """Robust known-light diffuse estimate for aligned views of one UV chart.

    rgb: V x H x W x 3 linear observations. gain: V x H x W or V x H x W x 3
    linear response of a white diffuse material. Optional additive specular has
    rgb shape. Confidence is V x H x W coverage in [0, 1]. Missing observations
    must still be finite. Use clip=None for unclipped HDR input. floor is the
    minimum usable gain in every channel. tolerance is the outlier cutoff in
    linear reflectance. min_views counts inliers, with a strict majority of
    eligible confidence required. At least two distinct captures are needed.
    """
    rgb, gain = np.asarray(rgb), np.asarray(gain)
    if rgb.ndim != 4 or not rgb.size or rgb.shape[-1] != 3 or rgb.dtype.kind != "f":
        raise ValueError("Expected linear V x H x W x 3 floating point RGB")
    views, h, w, _ = rgb.shape
    if gain.shape not in (rgb.shape, rgb.shape[:-1]) or gain.dtype.kind != "f":
        raise ValueError("Expected floating white diffuse gain with one or three channels")
    if confidence is not None:
        confidence = np.asarray(confidence)
        if confidence.shape != rgb.shape[:-1] or confidence.dtype.kind not in "fb":
            raise ValueError("Expected a Boolean or floating V x H x W confidence mask")
    if specular is not None:
        specular = np.asarray(specular)
        if specular.shape != rgb.shape or specular.dtype.kind != "f":
            raise ValueError("Expected linear specular contribution matching RGB")
    if not _count(min_views) or not 2 <= min_views <= views or not _count(chunk):
        raise ValueError("Expected 2 <= min_views <= view count and positive integer chunk")
    if (not _positive(floor) or not _positive(tolerance)
            or (clip is not None and not _positive(clip))):
        raise ValueError("Expected positive floor, tolerance and clip or clip=None")

    albedo = np.zeros((h*w, 3), np.float32)
    support = np.zeros(h*w, np.float32)
    residual = np.zeros(h*w, np.float32)
    counts = np.zeros(h*w, np.int32)
    stats = dict(views=views, texels=h*w, hidden=0, saturated=0, dim=0,
                 implausible=0, discordant=0, inliers=0)
    step = min(int(chunk), max(1, 65536//views))
    for start in range(0, h*w, step):
        stop = min(h*w, start+step)
        y, x = np.divmod(np.arange(start, stop), w)

        def read(field):
            block = field[:, y, x].astype(np.float64, copy=False)
            if not np.isfinite(block).all() or (block < 0).any():
                raise ValueError("Expected finite nonnegative observations, weights and responses")
            return block

        sample = read(rgb)
        light = read(gain)
        if light.ndim == 2:
            light = light[..., None]
        weight = np.ones(sample.shape[:-1]) if confidence is None else read(confidence)
        if (weight > 1).any():
            raise ValueError("Expected confidence in [0, 1]")
        valid = weight > 0
        stats["hidden"] += int((~valid).sum())
        if clip is not None:
            clipped = (sample >= clip).any(axis=-1)
            stats["saturated"] += int((valid & clipped).sum())
            valid &= ~clipped
        strength = light.min(axis=-1)
        stats["dim"] += int((valid & (strength < floor)).sum())
        valid &= strength >= floor
        if specular is not None:
            sample = sample - read(specular)
        ratio = np.divide(sample, light, out=np.zeros_like(sample), where=valid[..., None])
        bad = ((ratio < -tolerance) | (ratio > 1+tolerance)).any(axis=-1)
        stats["implausible"] += int((valid & bad).sum())
        valid &= ~bad
        weight = np.where(valid, weight, 0.)
        ratio = np.clip(ratio, 0., 1.)
        center = _median(ratio, weight)
        # Reject a complete observation on disagreement in any channel to
        # preserve real hue relationships across glints and occlusion edges.
        distance = np.max(np.abs(ratio-center), axis=-1)
        robust = np.maximum(0., 1.-np.square(distance/tolerance))**2
        accepted = valid & (robust > 0)
        stats["discordant"] += int((valid & ~accepted).sum())
        stats["inliers"] += int(accepted.sum())
        n = accepted.sum(axis=0)
        mass = (weight*accepted).sum(axis=0)
        total = weight.sum(axis=0)
        # High irradiance reduces observation noise after division.
        evidence = robust*weight*np.minimum(strength, 1.)**2
        norm = evidence.sum(axis=0)
        trusted = (n >= min_views) & (2*mass > total) & (norm > 0)
        coeff = evidence/np.where(norm > 0, norm, 1.)
        estimate = (coeff[..., None]*ratio).sum(axis=0)
        err = np.sqrt((coeff*np.mean((ratio-estimate)**2, axis=-1)).sum(axis=0))
        # Heuristic blend strength reflects absolute support and consensus.
        certainty = np.minimum(1., mass/min_views)*(robust*weight).sum(axis=0)/np.maximum(total, 1.)
        albedo[start:stop] = np.where(trusted[:, None], estimate, 0.)
        support[start:stop] = np.where(trusted, certainty, 0.)
        residual[start:stop] = np.where(trusted, err, 0.)
        counts[start:stop] = n
    stats["supported"] = int(np.count_nonzero(support))
    return DiffuseFusion(albedo.reshape(h, w, 3), support.reshape(h, w),
                         counts.reshape(h, w), residual.reshape(h, w), stats)
