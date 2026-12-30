"""Stamp a curved, asymmetrically fluted relief into a separately tessellated dial."""
import argparse
from pathlib import Path

import numpy as np

from greenware.measure.patch import disk_chart, extract_patch, sample_chart


def plate(segments, rings):
    angle = np.arange(segments) * (2*np.pi/segments)
    xy = np.column_stack((np.cos(angle), np.sin(angle)))
    coords = [np.zeros((1, 2))]
    faces = []
    for ring in range(rings):
        coords.append(xy * ((ring+1.) / rings))
        for j in range(segments):
            a = ring*segments+1+j
            b = ring*segments+1+(j+1)%segments
            if not ring:
                faces.append((0, a, b))
            else:
                faces.extend([(a-segments, a, b), (a-segments, b, b-segments)])
    pts = np.vstack(coords)
    return np.column_stack((pts, np.zeros(len(pts))))*.055, np.asarray(faces)


def sample():
    source, faces = plate(112, 24)
    v, f = plate(51, 15)
    x, y = source[:, :2].T / .055
    r = np.hypot(x, y)
    # A relief on the donor and a tiny doming already on the receiver.
    source[:, 2] = np.maximum(0., 1-r**2)**2 * (.003 + .012*r**2*np.sin(6*np.arctan2(y,x)) + .002*x)
    v[:, 2] = .003*(1-(v[:, :2]**2).sum(1)/.055**2)
    # The target retains its own positions, UVs and primitive indices.
    local, triangles, ids = extract_patch(v, f, np.ones(len(v), dtype=bool))
    uv = disk_chart(source, faces, source[:, :2])
    query = disk_chart(local, triangles, local[:, :2])
    chart = sample_chart(uv, faces, query)
    radius = np.linalg.norm(query, axis=1)
    if not chart.covered[radius < .98].all():
        raise RuntimeError("A donor sample is missing inside the working region")
    new = v.copy()
    strength = np.clip((1-radius)/.18, 0, 1)
    strength = strength**2 * (3-2*strength)
    new[ids, 2] += chart.interpolate(source[:, 2], outside=0.)*strength
    assert np.allclose(v[-51:], new[-51:])
    assert np.array_equal(new[:, :2], v[:, :2])
    return v, new, f


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=Path("out/relief"))
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    before, after, faces = sample()
    for key, points in (("before", before), ("relief", after)):
        path = args.out / (key+".obj")
        with path.open("w", encoding="ascii", newline="\n") as handle:
            np.savetxt(handle, points, fmt="v %.9f %.9f %.9f")
            np.savetxt(handle, faces+1, fmt="f %d %d %d")
    print(len(after), "points,", len(faces), "faces, peak relief (mm)",
          round(float(np.max(after[:, 2]-before[:, 2]))*1000, 4))


if __name__ == "__main__":
    main()
