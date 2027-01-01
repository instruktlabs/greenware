# Greenware

[![CI](https://github.com/instruktlabs/greenware/actions/workflows/ci.yml/badge.svg?branch=main)](https://github.com/instruktlabs/greenware/actions/workflows/ci.yml)
[![PyPI](https://img.shields.io/pypi/v/greenware.svg)](https://pypi.org/project/greenware/)
[![Python 3.11+](https://img.shields.io/badge/python-3.11%2B-3776ab)](docs/installation.md)
[![Apache 2.0 core and GPL 3 or later Blender add-on](https://img.shields.io/badge/license-Apache_2.0_%2B_GPL_3%2B-22654c)](LICENSING.md)
[![Discord](https://img.shields.io/badge/Discord-Join%20the%20community-5865F2?logo=discord&logoColor=white)](https://instruktlabs.com/discord/greenware)

[Explore the gallery](https://greenware.dev) · [Documentation](docs/README.md) · [Examples](docs/example-library.md) · [Engine support](docs/installation.md#editors-on-each-system)

**Build 3D game assets in Python. Revise them after they’re in the game.**

Change one line in [Aurelian](examples/aurelian/aurelian.gw.py) and a 1,873-metre ship gets a new silhouette. Set `arches = 3` instead of `arches = 6`. The supports spread out, their feet refit the curved deck and the two sides still match. Your teammate can review the entire edit in a diff.

<p>
  <a href="docs/showcase/aurelian-bow.webp"><img width="32%" alt="The open arches of Aurelian above the sunlit edge of a planet" src="docs/showcase/aurelian-bow.webp"></a>
  <a href="docs/showcase/ski-sim.webp"><img width="32%" alt="A skier in purple and teal crosses both skis in an Iron Cross above the trees and chairlift in Ski Sim" src="docs/showcase/ski-sim.webp"></a>
  <a href="docs/showcase/mongu-world.webp"><img width="32%" alt="Orange mongus perch on the clay and thatch letters of the Mongu World title" src="docs/showcase/mongu-world.webp"></a><br>
  <a href="docs/showcase/tides-floor.webp"><img width="32%" alt="Carved lions flank the brass tide clock beneath the painted vault of Gallery of Tides" src="docs/showcase/tides-floor.webp"></a>
  <a href="docs/showcase/saltline-harbour.webp"><img width="32%" alt="Redline and Afterglow face off on the terraced high street of Saltline above the harbour" src="docs/showcase/saltline-harbour.webp"></a>
  <a href="docs/showcase/dove-wash.webp"><img width="32%" alt="Joshua trees, eroded rock and a concrete road culvert across Dove Wash" src="docs/showcase/dove-wash.webp"></a>
</p>

[Ski Sim](https://skisim.app/) uses Greenware for its skier, gear, trees and chairlifts. **Mongu World** is in development on the Terrakotta Engine, with Greenware models for its villages and climbable title.

[Get started](#start-locally) · [Try the ship](examples/aurelian/README.md) · [Explore the scenes](#choose-a-starting-point) · [Choose an engine](#bring-it-into-a-game) · [Use an agent](#work-with-an-agent) · [Contribute](#contribute)

Greenware builds a model, a sheet of views and a report from a Python program. Keep the source in Git. Deliver a GLB and the material, joint, collision and attachment data your game needs.

- **Model the relationships.** Change the width of a model and its supports, attachment points and collision can move with it.
- **Catch a bad edit.** Compare matching cameras, measure gaps or set a triangle budget. If a build misses its budget, the report shows the numbers and the last good bundle stays intact.
- **Keep the game’s edits.** Try a revision on a placed asset, then save and reopen the project. [See which edits each importer can preserve](docs/engines.md#rehearse-an-update).

## Start locally

On Windows, macOS or Linux, [create a virtual environment](docs/installation.md#create-a-virtual-environment) with Python 3.11 or later, activate it and run

```sh
python -m pip install greenware
greenware discover --capabilities
```

Try Greenware with [any example](docs/example-library.md) or [your own project](docs/authoring.md).

Greenware supports native wheels for x86-64 Windows and compatible x86-64 Linux systems. On a Mac, pip selects the portable wheel. The Linux checks include Blender, Godot, three.js and Unity. Mac editor imports and Linux Unreal still need verification.

You can also [install a local wheel](docs/installation.md#install-one-wheel) or build from a checkout. You can model, rig, preview and export GLBs without Blender or a game editor. Pictures need a working WebGPU graphics driver.

For a checkout, [install uv](docs/installation.md#work-from-a-clone) and Node with npm. From the repository root on **Windows, macOS or Linux**, run

```sh
uv sync --locked --python 3.13 --all-extras --all-groups
npm ci --ignore-scripts
```

Activate the environment in your terminal. Keep it active as you change directories.

| Windows · PowerShell 7 | macOS · zsh | Linux · bash |
| --- | --- | --- |
| `. ./.venv/Scripts/Activate.ps1` | `source .venv/bin/activate` | `source .venv/bin/activate` |

Run `greenware discover --capabilities` to see the Python environment, accelerator and available readers. Earlier native builds also passed checks on Apple silicon. Intel Macs remain unverified. For matching automatic UV layouts across machines, follow the [xatlas build guide](docs/uv-portability.md). See [platform verification](docs/native-wheel.md#platform-verification) and [editor support](docs/installation.md#editors-on-each-system).

The portable wheel includes the SDK, CLI, MCP server, agent skills, [editable examples](docs/example-library.md) and [engine helpers](docs/engines.md). The [native wheel](docs/native-wheel.md) adds a compiled accelerator.

<a id="build-a-bench"></a>

## Optional tutorial · Revising a bench

From a **new, empty project folder**, copy the bench from the installed example library. These commands work in PowerShell 7, zsh and bash.

```sh
greenware examples --query bench
greenware examples --copy example:trailstop/bench --out programs
greenware build --program programs/trailstop/bench.gw.py --out out
greenware measure --bundle out/bench --contacts
greenware check --bundle out/bench
```

Open **`out/bench/sheet.png`**. Four boards sit on two painted supports. Look for the 10 mm spaces between the boards and the contact between the back and both uprights. The 1.4 m seat is 0.45 m high. The three distance levels draw 972, 204 and 192 triangles. Two simple collision boxes stay separate from the visible boards.

The [program](examples/trailstop/bench.gw.py) uses metres, degrees, +Z up and −Y forward. The same width sets the seat length, moves the supports and positions two sitting points. Here is the attachment calculation from `build(p)`. The intervening board and support code is omitted.

```python
span = p.width - .32
brace = beam("brace", (span, .048, .085), (0, 0, .31))
for sign, name in ((-1, "left"), (1, "right")):
    bench.attach(name, on=brace, at=(sign * span / 2, 0, .14))
```

### Check the shape before painting

```sh
greenware picture --bundle out/bench --clay
greenware picture --bundle out/bench --cameras out/bench/pictures/clay.cameras.json --no-follow --name finish
```

Compare `pictures/clay.png` and `pictures/finish.png` inside the bundle. The six cameras keep the same framing. [Clay mode](docs/authoring.md#inspect-the-shape-in-clay) leaves the materials and model untouched.

### Make a second version

Widen the seat, change the paint and keep the first bundle for comparison.

```sh
greenware build --program programs/trailstop/bench.gw.py --params '{"width":1.8,"paint":"#20458b"}' --out studies
greenware check --bundle studies/bench --against out/bench
greenware measure --bundle studies/bench
```

Open `studies/bench/sheet.png`. The sitting points move from ±0.54 m to ±0.74 m along X. Their names stay `left` and `right`. Read the changes reported by `--against` and use `measure` to check dimensions. A successful rebuild alone cannot prove a saved game still works. Command-line parameters apply to one build. Edit the source to change the defaults.

To keep this version under the same name, [save a reviewed revision](docs/collections.md#save-what-you-inspected) in a workspace. To start a new asset, [remix the saved revision](docs/collections.md#make-the-second-model) with a new name and its original credit. For a received asset, [inspect it before running its Python](docs/program-trust.md).

## Choose a starting point

### Finished scenes

Run `greenware examples --tag showcase` to find nine editable examples. Four of the images above are cinematic renders of those examples. Ski Sim and Mongu World are separate games. The [interactive gallery](site/README.md) loads optimized GLBs in Three.js and shows live renderer counts. Greenware builds the models and layouts. Lighting, water and atmosphere belong to the presentation.

**[Aurelian](examples/aurelian/README.md) and [Meridian Anchorage](examples/berth/README.md)**

The ship and its berth have separate programs. Try the change yourself. Keep the two builds side by side and inspect the spacing along the deck.

```sh
greenware examples --copy example:aurelian --out ship
greenware build --program ship/aurelian/aurelian.gw.py --out six
greenware build --program ship/aurelian/aurelian.gw.py --params '{"arches":3}' --out three
greenware check --bundle three/aurelian --against six/aurelian
```

**[Gallery of Tides](examples/gallery/README.md)**

Eighteen models make up the observatory. One [marble lion](examples/gallery/lion.gw.py) stands on both sides of the aisle. Follow the placements in the [scene program](examples/gallery/tides.scene.gw.py), then set `exhibits` to `"lions"` to clear the clock and griffins while keeping the architecture.

**[Saltline](examples/saltline/README.md)**

A limestone town above a working harbour, with two clothed, rigged characters ([Redline](examples/saltline/redline.gw.py) and [Afterglow](examples/saltline/afterglow.gw.py)). Start with a single building or tree (`townhouse.gw.py` or `street_pine.gw.py`), then inspect how [layout.py](examples/saltline/layout.py) places the terraces, traffic and pier.

**[Dove Wash](examples/dove/README.md)**

An eroded desert wash with Joshua trees, flowering scrub, a concrete culvert, a steel trestle and the [Kestrel 450](examples/dove/kestrel.gw.py) street motorcycle. Pass `--params '{"runoff":1}'` to flood the wash with runoff water.

**[The Pump Vault](examples/pumpvault/README.md)**

Seven brick bays share a [survey](examples/pumpvault/survey.py). The same measurements place the service walks, bridges and lamps and guide the [camera and navigation checks](examples/pumpvault/navigation.py).

### Focused studies and reusable parts

Use `greenware examples --tag technique` for a small study of one operation. Use `--tag component` for individual parts from a larger scene.

| Learn | Starting point | Try changing |
| --- | --- | --- |
| Rigging and clothing | [Surveyor](examples/surveyor/README.md) | Watch the badge swing, then remove the vest and compare the planted boots. |
| Vehicle controls | [Pipit mail truck](examples/pipit/README.md) | Lengthen the wheelbase and test the steering, cargo point and tailgate. |
| Edge treatments | [Work light](examples/solid_edges/README.md) | Round the housing and check the axle holes. |
| Scene revisions | [Aurora Pass](examples/aurora_pass/README.md) | Rotate a trolley and recheck the luggage sockets. |
| Terrain | [Ridge Lake](examples/ridge_lake/README.md) | Change the tree count and inspect the porch approach. |
| Vegetation | [Frostwater](examples/frostwater/README.md) | Change the pioneer's seed and inspect the canopy from four sides. |

Search across all groups with `greenware examples --query "marble lion"`. Add `--json` for the suggested edit and [required extras](docs/example-library.md#requirements). Copying an ID brings the whole workshop, including the helpers the program imports.

Use [material maps](docs/authoring.md#surface-relief-and-cavities) for fine relief, [rigging and named actions](docs/rigging.md) for motion and [surface reduction](docs/retopology.md) to make economical far levels. A scene can reuse identical meshes across placements and set a budget for the whole view.

## Bring it into a game

Keep the **author bundle** for editing and future revisions. Export each runtime copy to a fresh folder. The GLBs carry the rendered geometry. The sidecar and inventory connect them to the names, levels, materials and game data the importer expects.

```sh
greenware export --bundle studies/bench --out delivery/bench-blue --runtime
greenware importers --all-helpers --out out/importers --json
```

Give the game the whole `delivery/bench-blue` directory. A runtime copy omits the Python program and editable parts. [Stamp a handoff](docs/workspaces.md#deliver-a-dated-copy) for a dated receipt or [prepare one optimized GLB](docs/runtime-optimization.md) for a standalone viewer.

| Target | Helper and scope | Revision check |
| --- | --- | --- |
| [three.js](importers/greenware-three/README.md) | Load a folder or game-owned bytes. Supports assets, keyed scenes and optional mesh compression. | Load the replacement with `previous` before detaching the old model. |
| [Godot](importers/greenware-godot/README.md) | Editor add-on and scripts for assets and keyed scenes | Reopen the saved scene and check owners, material overrides and joint poses. |
| [Blender](importers/greenware-blender/README.md) | Add-on ZIP for assets, rigs and scene collections | Reopen the saved file and check active actions, project paint and rig edits. Use full author bundles for updates. |
| [Unity](importers/greenware-unity/README.md) | Local editor package with glTFast for individual assets | Pass the placed instance to a revision and verify its role overrides. |
| [Unreal](importers/greenware-unreal/README.md) | Editor Python package for assets, named character sequences and static instanced maps | Reopen a saved map and check shared meshes and local changes. Use full author bundles for updates. |
| [Roblox Studio](importers/greenware-roblox/README.md) | Local editable model and explicit mesh comparison (verified on Windows) | Reopen the local place and restore the editable model. Review the split and byte-weight conversion for skinned meshes. |
| [s&box](docs/sbox.md) | Separate static ModelDoc export with `greenware importers --sbox` | [Verify the compiled model](docs/sbox-editor.md) in a scratch project. |

[Choose an editor for your system](docs/installation.md#editors-on-each-system). Greenware’s Studio checks have run on Windows. The s&box editor check currently requires Windows. Its separate ModelDoc source export works without an editor.

**Check the browser import.** This example needs Chrome or Chromium and the [`three` extra](docs/installation.md#add-only-what-your-task-needs). The checkout setup above includes the extra. A fresh workspace has no external readers selected. Set your browser path and choose `three` for this check.

**Windows · PowerShell 7**

```powershell
$env:GREENWARE_CHROME = "C:/Program Files/Google/Chrome/Application/chrome.exe"
greenware matrix --bundle delivery/bench-blue --engines three
```

**macOS · zsh**

```sh
export GREENWARE_CHROME="/Applications/Google Chrome.app/Contents/MacOS/Google Chrome"
greenware matrix --bundle delivery/bench-blue --engines three
```

**Linux · bash**

```sh
export GREENWARE_CHROME="$(command -v google-chrome-stable || command -v google-chrome || command -v chromium || command -v chromium-browser)"
greenware matrix --bundle delivery/bench-blue --engines three
```

To compare against Blender as well, install Blender and use `--engines three blender`. The [optional add-on](importers/greenware-blender/README.md) lets you import and revise assets in your own Blender projects.

Review the differences and open the picture named in the result. With multiple readers, also inspect `delivery/bench-blue/matrix/matrix.png`. Run `greenware targets --use three` in an initialized workspace to save your choice for future checks. Request Studio explicitly with `--engines roblox`.

The matrix checks the import. [Rehearse a saved-project revision](docs/engines.md#rehearse-an-update) separately. Move the prop, assign a game material, save and reopen. Try an incomplete revision first, then a compatible change. Verify both the new dimensions and the edits you meant to keep.

## Work with an agent

The Python SDK, CLI and local MCP server share the same authoring operations. To make another width study from Python, run this in the folder used for the bench.

```python
import greenware as gw

study = gw.build(program="programs/trailstop/bench.gw.py", params={"width": 1.6}, out="wide")
report = gw.measure(bundle=study.bundle)
print(report.levels[0]["bounds_m"], report.attachments)
print(gw.check(bundle=study.bundle, against="out/bench").ok)
```

For CLI or Python SDK work with local agent skills, run `greenware init --path workshop --skills`.
For MCP, choose your client instead. This example sets up Codex in a new folder.

```sh
greenware init --path workshop --harness codex
greenware workspace --path workshop
```

The workspace starts with Greenware’s built-in renderer and no external readers. To prepare for browser and Godot import checks from the start, add `--targets three godot` to `init`. To choose later, run `greenware targets --use three godot` inside the workspace and [install the reader dependencies](docs/installation.md). Changing targets alone does not install anything.

Open `workshop` in the client. It contains a project guide, MCP configuration and skills for authoring, refinement, verification, remixing, retopology and animation. [Other client setups](docs/workspaces.md#client-settings) include Claude Code, Cursor, OpenCode, Copilot and Antigravity.

Try this brief in the new workspace. To launch the server manually from the parent folder, run `greenware mcp --workspace workshop`.

> Confirm the workspace with `discover`. Copy `example:trailstop/bench` into `programs` with the CLI. Build the original and a 1.6 m version in separate folders. Compare them from the same angle in clay. Measure both sitting points and tell me whether their names changed. Show me the two pictures and the measurements.

[Write a program from scratch](docs/authoring.md) · [Repair a moved workspace](docs/workspaces.md)

## Contribute

We welcome contributions, including a better example, a clearer guide or a fix for a game importer. A good first contribution starts with a model. Pick a [technique study](docs/example-library.md#pick-a-reference-for-the-job), change one thing and show what happened. A tiny program that reproduces a broken joint, a misplaced attachment or a failed import is especially useful. If you have an example to share, include an edit someone else can try and tell them what to look for.

Read [CONTRIBUTING.md](CONTRIBUTING.md) for local setup, focused checks and how to submit a change. For an overview of the system, see the [guide index](docs/README.md) and the [operation reference](docs/spec.md).

## License

Greenware’s core and Python examples, except [`examples/bane/`](examples/bane/README.md), use [Apache 2.0](LICENSE). The optional [Blender add-on](LICENSING.md#blender-add-on) uses GPL-3.0-or-later. The [listed showcase assets](LICENSING.md#showcase-art) are [CC0](CC0-1.0.txt). You can use them in a commercial game without credit. The CC0 dedication does not cover the Ski Sim or Mongu World screenshots or game assets. The Pump Vault character is fan art of a third-party character, not affiliated with or endorsed by its owner, and is excluded from these grants. Supplied references and brand marks are excluded too. See [licensing and third-party notices](LICENSING.md) before redistributing a bundle.

Made by [Instrukt Labs](https://github.com/instruktlabs).
