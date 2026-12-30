# Build an instanced audience or pedestrian group

Create or obtain cleared portraits and garment panels. A practical portrait brief is a grid
of distinct fictional adults with neutral expressions, matched framing, even light, eyes level,
no text, unobstructed chin and a margin around every head. Keep the prompts, permission record,
landmark edits and original images offline. Provide an alternative using drawn tiles.

Choose a small library of low-cost meshes. Separate head shape, hair, pose, outfit, tint and
expression. Fit a single clean portrait to each modeled face. Measure eye midpoint, pupil
distance and the vertical centres of nose, mouth and chin within each tile. Check these points
by hand after any detector runs. Use top-left pixel coordinates. Inspect the tile when the
ordered landmark check fails. Do not silently substitute another face.

~~~python
from greenware.crowd import assign, portrait_uv

# A seated audience with a centre aisle. Reserve paths before assigning appearances.
seats = [(col + (col >= 3), 0, row) for row in range(4) for col in range(6)]
queue = [(0, 0, i*.9) for i in range(24)]
for places in (seats, queue):
    cast = assign(places, faces=range(8), outfits=range(3), seed=9, repeat_m=1.1)
    print(cast["closest_repeat_m"], cast["combinations"])

# Left and right points in image order, then nasal base, lips, chin.
uv = portrait_uv([[-.5,0],[.5,0],[0,1],[0,2],[0,3]],
                 landmarks=(125,115,65,152,187,235,256,256),
                 tile=4, grid=(4,2), gutter=4)
~~~

The coordinates on the head should use a pupil distance of one and piecewise vertical
bands through the landmarks. Map the full visible patch, then feather toward the temples
and the neck with sampled skin tone. Keep the eye and mouth painted only on distant heads.
Use a separate UV set for clothing. Dilate the image at tile edges and check mip levels.
A UV clamp alone cannot prevent low-resolution bleed. Verify grazing profiles, wrists,
necklines and seams under moving lights.

The assignment is deterministic in anchor order. Give prominent positions priority.
If spacing fails, add faces or change seating order. Store xyz, face, outfit and phase
as instance data. Batch by geometry and material. Use a shared clock, delayed local
reactions with decay, and a cap on overlapping events. Keep gestures readable in silhouette.
At closest distance, upgrade to moving eyes and hands. At distance, check that static face
shadows stay plausible. Record visible counts, draws, bytes, allocated texture memory,
frame-time percentiles and nearest repeats for the same cameras across revisions.

Discover `three-vat` to compare baked clips against instanced gestures. Use
`greenware.crowd.select_lods` with projected pixel height and prior levels to reduce
switching near a boundary. Test a static shot and a camera push in each direction.
Check the ID pass outside timed intervals. Compare the nearest person and rear rows
separately. See `docs/instancing.md` for the optional baker and the memory budget.
