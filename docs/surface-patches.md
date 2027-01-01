# Repair a patch of a mesh

Experimental: names and results may change between releases.

Use these on a small area that a warp, a fit or an import left with bad triangles, or to bring a detail over from
another mesh. They work on arrays, keep every vertex and triangle in its place in the list, and leave UVs and weights
alone. Weld copies of a vertex along a seam first, as in [Edit a surface from a place you picked](surface-hits.md).
Every example here is in metres.

## Bring a detail over from another mesh

Two meshes of the same shape rarely have the same triangles. Lay the same area of both flat, then look each vertex of
one up in the other. `disk_chart` and `sample_chart` need the `runner` extra.

```python
import numpy as np
from greenware.measure.patch import disk_chart, extract_patch, sample_chart

def sheet(n):
    y, x = np.mgrid[-1:1:n * 1j, -1:1:n * 1j] * .1
    row = np.arange(n * n).reshape(n, n)[:-1, :-1].ravel()
    return (np.column_stack((x.ravel(), y.ravel(), np.zeros(n * n))),
            np.vstack((np.column_stack((row, row + 1, row + n + 1)), np.column_stack((row, row + n + 1, row + n)))))

donor, donor_faces = sheet(41)
donor[:, 2] = .01 * np.exp(-((donor[:, 0] - .03) ** 2 + donor[:, 1] ** 2) / .0004)     # a raised stud
target, target_faces = sheet(24)

a, a_faces, a_ids = extract_patch(donor, donor_faces, np.ones(len(donor), bool))
b, b_faces, b_ids = extract_patch(target, target_faces, np.ones(len(target), bool))
found = sample_chart(disk_chart(a, a_faces, a[:, :2]), a_faces, disk_chart(b, b_faces, b[:, :2]) * .999)
height = found.interpolate(donor[a_ids, 2])
assert found.covered.all()
target[b_ids, 2] = height
print("the stud is", height.max(), "high at", target[height.argmax()])
```

1. Mark the same area on both meshes. `extract_patch` keeps its largest piece and tells you where each vertex came
   from. The area needs one outer edge and no holes.
2. Give both charts the same plane, with its origin inside the area. The charts line up by the direction of the outer
   edge from that origin. Inside, they follow the shape of each mesh and know nothing of features: when a nose or a
   bolt must land on its twin, compare the two charts first.
3. A circle drawn with few points lies inside one drawn with many, so a vertex on the outer edge can miss. That is why
   the chart above is scaled by .999. A miss is NaN and `covered` is False. Never write a miss as zero.
4. Fade a change of position to nothing toward the outer edge, so the area still meets the rest of the mesh.

## Find shading that is turned over

A vertex normal can point into the surface while every triangle still faces out. It shows as a dark speck.

```python
from greenware.measure.patch import normal_agreement

normals = np.tile([0., 0., 1.], (len(target), 1))
normals[100] *= -1
got = normal_agreement(target, target_faces, normals)
print("turned over:", got.opposed, "worst angle:", np.nanmax(got.angle_deg))
```

`unresolved` lists vertices with no answer, such as one with a zero normal. `opposed_corners` lists single triangles
that a normal points through, which happens on narrow ones beside a sharp edge and is not always a fault. Mend what
made the bad normal where you can: computing all normals again also rounds your hard edges.

## Measure how sharply an area bends

A change that suits one shape can put a crease in the next. Measure the same area on a shape you trust and on the new one.

```python
from greenware.measure.patch import region_bends

smooth, grid = sheet(41)
dented = smooth.copy()
dented[:, 2] += .02 * np.exp(-(dented[:, 0] / .006) ** 2)
area = {"middle": abs(smooth[:, 0]) < .03}
before, after = (region_bends(p, grid, area, height=.0002)["middle"] for p in (smooth, dented))
print("bend", before.bend_deg, "->", after.bend_deg, "sharpest at", after.at)
```

`bend_deg` is the angle that 99 in 100 edges stay under, so one stray edge does not decide it. `height` leaves out
triangles that are nearly a line, whose direction means nothing. It compares shapes. It does not know which creases
belong there.

## Measure how much a body holds and how far round it is

```python
from greenware.measure.proportions import enclosed_volume, girth

turn, height = np.meshgrid(np.arange(48) * np.pi / 24, np.linspace(0, .5, 21))
radius = .06 - .02 * np.exp(-((height - .2) / .08) ** 2)     # a limb that narrows at 20 cm
ring = np.arange(960).reshape(20, 48)
after = np.roll(ring, -1, axis=1)
limb = np.column_stack(((radius * np.cos(turn)).ravel(), (radius * np.sin(turn)).ravel(), height.ravel()))
limb = np.vstack((limb, [[0, 0, 0], [0, 0, .5]]))            # the middles of the two ends
skin = np.vstack([np.column_stack([a.ravel() for a in f]) for f in (
    (ring, after, after + 48), (ring, after + 48, ring + 48),
    (after[0], ring[0], np.full(48, 1008)), (ring[-1] + 48, after[-1] + 48, np.full(48, 1009)))])
print("litres", 1000 * enclosed_volume(limb, skin))
for z in (.2, .4):
    print("round", girth(limb, skin, at=(0, 0, z), along=(0, 0, 1)).tape)
```

- `enclosed_volume` needs a closed surface and names the place where one is open. Pass the body without its clothes,
  because space that two pieces share counts twice.
- `girth` cuts square to `along` and measures the one outline that goes around `at`, so the other leg is left out.
  `tape` is a tape pulled tight and bridges hollows. `outline` follows them. The body can be open elsewhere.

## Open a fold that is too sharp

```python
from greenware.measure.patch import soften_folds

dented = sheet(9)[0]
dented[40, 2] = .06
faces = sheet(9)[1]
free = np.linalg.norm(dented[:, :2], axis=1) < .06
result = soften_folds(dented, faces, free, angle_deg=50, distance=.02)
print("sharpest fold", result.peak_before, "->", result.peak_after, "largest move", result.max_move)
```

Only `free` vertices move, never those on the outer edge, and none further than `distance`. It can stop above the
angle you asked for. Leave creases that belong there out of `free`.

## Widen triangles that are nearly a line

On a triangle that is almost flat, a rounding error in one corner can turn its normal by a large angle. Widen it before
you animate or compress the mesh.

```python
from greenware.measure.slivers import condition_slivers

points = np.array([[-.01, 0, 0], [.01, 0, 0], [0, .00002, 0], [0, -.01, 0], [-.01, .01, 0], [.01, .01, 0]])
faces = np.array([[0, 1, 2], [0, 3, 1], [0, 2, 4], [4, 2, 5], [5, 2, 1]])
free = np.arange(len(points)) == 2
fit = condition_slivers(points, faces, free, ratio=.05, height=.0008, distance=.001)
short = fit.selected & (fit.after < fit.requested * .999)
print("widened", fit.selected.sum(), "still short", short.sum(), "height", fit.after[0])
```

A triangle should stand `ratio` times its longest edge tall, and no more than `height`. Pass at least one ring of sound
triangles around the ones you free, since they say which way is up. Keep seams, creases and open edges out of `free`.

## Before you smooth an area with another tool

`greenware.measure.fairing.fairing_mask(positions, triangles)` gives a weight for each vertex: 0 beside open edges and
where the surface passes through itself, 1 where it is safe to smooth.

## Check the result

None of these looks at the rest of the asset. After any of them, compute the normals again and look at the area from
two sides, with the mesh in the poses that bend it. Rebuild, then run `greenware measure --bundle out/<asset>` to see
whether parts now meet or the surface crosses itself.
