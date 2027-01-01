# Greenware operation reference

**Operations.** One table, each operation taking and returning plain data with a JSON schema:

| Operation | Does |
|---|---|
| `init` | makes a workspace (a uv project with `programs/`, `out/` and `.greenware/`), records its targets and wires it into a harness; with the skills it writes a short guide for the agent, `AGENTS.md`, and the grammar card |
| `discover` | searches the part kinds, level rules, behaviours and example programs; its capabilities answer names the installed version and the workspace's root, and lists in plain words the limits an author can reach and the program's time limit (`author_limits`). With no arguments it returns the grammar card |
| `build` | runs a program, draws, levels, measures, views, and writes the bundle; its answer gives the seconds each stage took (`timing_s`), which no fingerprint, recipe or revision holds |
| `build_many` | builds a list of programs, a folder or a pattern as `build` does, with a row for each: built, unchanged or refused. One refusal does not stop the rest. Experimental |
| `source` | reads a program, or the part a search finds. It also reads a packaged example by its ID |
| `edit` | makes exact replacements in a program, then builds |
| `sheet` | draws asset reviews by side, distance, group, value or wind. Use `picture` on MCP. A plain asset `picture` returns a review sheet. With `clay=True` it draws six shape views. |
| `measure` | all the measures, or one question, such as the gap between two parts |
| `check` | rebuilds and compares with the recorded fingerprint. It refuses a failed build's folder |
| `matrix` | imports a bundle into each engine and returns the receipts. It refuses a failed build's folder |
| `roblox` | prepares a local Studio preview or an editable model with all levels and a restore helper. [Enable the Studio reader](engines.md#configure-the-installed-tools) to check a local import |
| `picture` | one labelled sheet of views from chosen cameras, with the cameras saved beside it. Choose a camera by eye and target or aim at a group, attachment point or the whole asset. The `orbit`, `sides` and `parts` presets support a caller-set grid, per-cell overrides, one signed world cube with a camera caption per view, calibrated orthographic scale bars and optional overlays. Attachment points appear as dots. Each view can request exact socket names with `attachment_labels` or one local front direction with `attachment_facing`. The collider overlay draws wireframes. Sheets save `cameras-3`, and a cameras file in an earlier format is refused |
| `compare_views` | compares two saved pictures of one view, or up to 16 pairs, from any program: changed pixels, where they are, colour difference and outlines. It draws nothing and reads no bundle. See [Compare two pictures](vision.md) |
| `qa_run` | reviews a set of matched pictures that an engine saved, named in a JSON manifest: every pair as `compare_views` does, changed objects, depth and normals, and motion over a sequence. See [Review a set of captures](qa.md) |
| `importers` | writes the packaged Blender add-on and Unreal importer, or static s&box sources with `--sbox` |
| `update` | applies a revised bundle to a placement and reopens it in a fresh editor process. Blender writes a new scene file. Unreal writes a revised project copy by default, preserves the source project and reports the shared mesh asset path. Other placements that reference that mesh in the revised project see the change. |
| `save` | pins a reviewed bundle generation in a local collection with author, model and harness credit |
| `fetch` | verifies a saved revision and copies its inventoried files to a new folder. Both collection commands are available in Python, on the CLI and through `greenware mcp --collection` |
| `export` | copies a bundle or saved revision to a fresh destination, optionally with earlier programs or as a runtime copy without a program |
| `first_look` | redraws received asset data without reading or running the program. The game preview and pictures go to a new folder. Optional clay affects only the pictures. |
| `remix` | inspects a saved revision, then copies the program with its lineage under a new name. Available in Python and on the command line |
| `checkout` | inspects a saved revision and, with explicit trust, restores its working files and supplied edit bases under the original name. Available in Python and on the command line |

Owner commands sit beside the operation table. `targets` sets the workspace destinations.
`trust` and `packages` manage execution choices. [Workspace upkeep](workspaces.md) covers
`workspace` for checks, repair and upgrades, and `stamp` for a dated, inventoried copy.
These commands are outside the MCP tool list. `greenware --help` lists available commands.
