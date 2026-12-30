# Inspect a bright pixel or single-frame streak

A single hot pixel can be hard to see in mean image error. This optional OpenCV check measures small local peaks at original resolution. It handles a painted dial, moving vehicle, foliage, garment, face or an entire scene. It does not edit the image.

## Run a controlled test

With `greenware[vision]` installed, run this example in a source checkout using a fresh directory.

```sh
python tools/qa_sparkles.py out/bright-panel
greenware qa run --manifest out/bright-panel/captures.json --out out/recheck --sparkles 40
```

A textured panel shifts four pixels right and two down each frame. A painted dot and a printed dash move with it. The middle candidate frame also contains a one-pixel flash and a ten-pixel streak. Open **Bright points and streaks** in the middle view of `index.html`. The two injected events should read **unmatched** and **single-frame**. The two permanent marks should read **matched** and **repeated**. Examine the before and after crops at 5× magnification. The circle identifies the sample location, and each heading gives its local brightness excess.

## Inspect your own job

Add `--sparkles 40` to [QA](qa.md), set `"sparkles": 40` at the top level of a capture manifest or pass `sparkles=40` to the SDK or MCP operation `qa_run`. An operation argument overrides the manifest. Omit both to leave the extra analysis off. A [studio GLB comparison](studio.md) can use the same option. Choose a matched revision for a control when possible. Comparing against gray clay may identify every reflective marking as new.

- Export lossless frames before scaling. Preserve identical cameras, lights, timing, exposure, tone mapping and backdrop on both sides. Apply a display matte to transparent beauty passes where appropriate. Supply matching foreground masks or use a stable surface ID to exclude distracting objects. The QA check keeps only fully supported 3 × 3 interiors and excludes alpha below 250. To inspect composited edges explicitly, use opaque display captures.
- Start at 40 brightness codes and tune on development shots. The detector uses positive OpenCV RGB-to-gray luma differences against a 3 × 3 median. A 5 × 5 median of absolute differences penalizes noisy areas at three times that noise estimate. A point must also rise above interpolated opposite neighbors on four axes. Thin components spanning 4–96 pixels can retain a continuous bright axis. Broad lights, dim colored pulses, dark spots and events on mask borders need separate checks.
- A comparable peak in the paired image within one pixel and at least half the local excess is **matched**. A missing control mask is **unsupported** where it provides no evidence. Unmatched marks may warrant a closer look. Use a second angle or a [surface pick](surface-hits.md) to check whether they belong to the design. A true defect can repeat on both sides.
- For motion include at least three ordered frames in one continuous shot. A sparse pyramidal Lucas–Kanade track on median-filtered context must return within 0.75 pixel and have local mean absolute error at most 10 codes. Each neighbor is checked within two pixels of the predicted position. Similar peaks in either neighbor yield **repeated**. Both neighbors must support an absent mark for **single-frame**. Weak texture, occlusion, ambiguous brightness or failed flow can yield **uncertain**. The first and last samples have no two-sided check. With a larger replay stride a single sample can span multiple actual frames. Never bridge cuts. Normal view-dependent glints and small aliased features can flash too.
- Inspect `qa.json` under `views.<name>.sparkles.before` and `.after`. Each retained event provides integer [column, row], box [left, top, width, height], area, kind, luma, local median, excess, strength and paired control. Interior sequence events also include neighbor coordinates and tracking evidence when available. Each side of a sequence lists the inspected interior frames with retained events and the number of unmatched single-frame marks. The report warns about candidate flashes. Inspect baseline flashes as well.
- The detector raises its working cutoff on dense patterns above 65,536 selected pixels. Equal-strength groups can be excluded together. Check `density_limited`, `cutoff`, `candidates` and `retained`. At most 64 events per side and view are retained for tracking. The magnified sheet shows up to three per side. Narrow the mask or rerun an aligned crop when the list is saturated. Full dense flow is independent and can stay off.

For an in-memory study the same detector accepts matching uint8 RGB arrays. Omit the optional control and both neighbors for a single frame. The mask is Boolean or uint8 with nonzero foreground. Prepare alpha, coverage and color space before passing the arrays.

```python
from greenware.measure.sparkles import detect_sparkles

result = detect_sparkles(frame, mask=visible, threshold=40,
                         control=approved, control_mask=approved_visible,
                         previous=prev_frame, previous_mask=prev_visible,
                         following=next_frame, following_mask=next_visible)
for event in result["events"]:
    print(event["pixel"], event["kind"], event["control"], event["motion"])
```
