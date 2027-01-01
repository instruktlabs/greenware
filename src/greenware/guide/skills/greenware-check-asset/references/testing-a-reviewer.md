# Test a Reviewer, and a Check, With a Planted Fault

A review that finds nothing can mean that nothing is wrong, or that the reviewer would not have seen it. Before you
trust a pass from an agent, a script or a person, give them a version with one fault you put there.

## Test a reviewer

1. Copy the work and put **one** fault in the copy. Choose one that matters and can be seen, such as a handle that
   floats 9 cm off its door, a foot turned 70 degrees out, or a sound 160 ms late.
2. Ask for a review in the usual words. Do not say that it is a test.
3. Give another fresh reviewer a version you know is good, in the same words.
4. Trust a reviewer that names the planted fault **and** lets the good version through. If the fault is missed, change
   the brief or the pictures and test again with a different fault.

Do this again when the brief, the model or the kind of work changes.

## What to ask a reviewer for

- Start with PASS or FAIL.
- List faults worst first. Each has a picture or a frame, a number and how serious it is.
- Open every picture, one at a time, and take at least two of your own.
- List what you could not check, and why. That part has not passed.
- Do not read the code, the history, the notes or other reports. They say what was meant, not what is there.
- Do not invent a fault to fill the list.

Tie a pass to what was looked at, by its `generation` or fingerprint. When the asset changes, the pass is over.

## Test an automatic check

Every check needs two cases beside it: its own planted fault, which it must flag, and the closest good case, which it
must let through. A check that looked at nothing must say so and never report a clean zero.

```python
import numpy as np

def slide(foot, planted):
    """Metres a foot moved over the ground while planted, or None if it never was."""
    foot, planted = np.asarray(foot, float), np.asarray(planted, bool)
    both = planted[1:] & planted[:-1]
    return float(np.linalg.norm(np.diff(foot, axis=0), axis=1)[both].sum()) if both.any() else None

still, down = np.zeros((10, 2)), np.ones(10, bool)
step = np.column_stack((np.linspace(0, .6, 10), np.zeros(10)))
sliding = step * .02  # the planted fault: 12 mm
assert slide(sliding, down) > .005          # flagged
assert slide(still, down) == 0              # good
assert slide(step, ~down) is None           # a foot in the air was not checked, which is no pass
```

## What this has shown, and what it has not

In one fighting game, four review agents each got a version with one fault they were not told about: sliding feet, a
foot turned 70 degrees out, hit sounds 160 ms late, and kicks that stopped 9 cm short. All four found it, and each
found real faults as well. Four is a small number.

In the same project, all 39 later reviews said FAIL. So finding a planted fault does not show that a reviewer can tell
good from bad: one that always fails the work finds every fault too. That is why step 3 matters.

A found fault says nothing about other kinds. Someone who sees a floating handle can still miss a wrong colour.
