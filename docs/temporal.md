# Screen-space motion review

Use the optional vision extra to check a turntable, camera fly-through, sliding door, rig, machine or vehicle. The same analysis can compare two renderers, two levels of detail or successive animation edits. Use the still-image comparison for local shape and material changes.

## A continuous shot

Install with pip install "greenware[vision]" or include --extra vision in a checkout sync. Run the command in the environment that contains the extra.

~~~sh
python -m greenware.measure.temporal shot.mp4 review/shot --start 12 --stop 132 --regions parts.json
~~~

Use zero-based decoded frame indices. Stop is exclusive. Omit the region file for a single full-frame trace. A region is a fixed rectangle [x,y,width,height] in pixels from the top left. Choose boxes at least 8 by 8 pixels. For two matched shots rendered side by side, place identical boxes in the corresponding halves.

~~~json
{
  "door before": [20, 80, 180, 220],
  "door after": [660, 80, 180, 220],
  "stationary reference": [245, 50, 150, 150]
}
~~~

Read timeline.png and motion.json together. The frame in each row is the second of the two frames in that measurement. Teal is the 90th percentile of movement among tracked features, in pixels per frame. Gold is the mean of the largest absolute colour-channel change at each pixel. The two panels share scales vertically. Red marks exact duplicate regions after decoding. A blank trace means fewer than four reliable point matches. Textureless areas, occlusion and large jumps can cause missing tracks. These have a null value. The largest change is a place to look, not a failure.

The module uses sparse Lucas-Kanade tracking, filters matches by a one-pixel forward and reverse consistency check and redetects features for each transition. It does not maintain part identity. Lighting, shadows and camera travel all contribute. Use a locked camera and a control region to isolate motion. Split at cuts and use constant-rate video. Confirm suspected hitches in native frames and correlate them with simulation time. A compressed duplicate can have small pixel differences. A world-space anchor or collision defect needs a separate geometry or joint check.

## Renderer integration

~~~python
from greenware.measure.temporal import analyse, timeline

# rgb_frames yields equal-size uint8 arrays, each shaped (height, width, 3).
data = analyse(rgb_frames, fps=60, regions={"wheel": [100, 120, 72, 72]})
timeline(data, "wheel.png")
~~~

Frame arrays avoid codec and re-encoding differences. For long captures, use bounded shot intervals. Input images are streamed and the output retains per-step metrics. Only use local clips from a trusted source.

Use [capture QA](qa.md) for paired PNG sequences with original replay ticks, holdouts and synchronized review.
