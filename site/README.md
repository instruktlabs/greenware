# Greenware gallery

The gallery pairs five live scenes with the [editable example library](../docs/example-library.md).
Try the three-arch and six-arch versions of Aurelian, open a model in the inspector,
or enter its environment. The model panel shows the current renderer counters. The
download panel reports the geometry in the file. Shadows and repeated objects can
make those numbers different.

| Scene | Editable programs | Viewer files |
| --- | --- | --- |
| The observatory | [Gallery of Tides](../examples/gallery/) | `tides` |
| Meridian Station | [Aurelian](../examples/aurelian/) and [Meridian Anchorage](../examples/berth/) | `aurelian`, `sparse` and `dock` |
| The Pump Vault | [The vault](../examples/pumpvault/) and [Bane](../examples/bane/) | `vault` and `figure` |
| Saltline | [The town and both characters](../examples/saltline/) | `saltline`, `redline` and `afterglow` |
| Dove Wash | [The wash, road and motorcycle](../examples/dove/) | `wash` and `runoff` |

The example browser opens on finished visual references. Techniques teach an operation
and scene parts show how a larger program fits together. Search covers all three.
The browser imports [the same index](../examples/index.json) as the Python library.
It shows the examples in that index and no others.
Bane is a runtime download with nine clips. His program is in the examples too. He is fan art, and no license is claimed for him.

## Run locally

The site uses TypeScript, Three.js, native HTML controls, local fonts and Vite.
Node 24.22 or later works for the build and the optional Cloudflare check. Run these
commands in `site/`. A plain checkout supports type checks and the transfer tests.

```sh
npm ci
npm test
npm run typecheck
```

For an interactive preview, stage the media first. The repository and Python package
exclude generated site media (aside from the curated root README stills under
`../docs/showcase/*.webp`, which are separate from `site/public/stills/`). The site needs
the approved models, stills and Sprout artwork.
Films are optional during development. To restore an approved local media snapshot,
copy its `public/` folder and, if present, its `.local/film.json` into a fresh `site/`.
Use the corresponding source revision. Keep the image and model staging directories
out of the web root. The local development server can access older staged versions.

```sh
npm run build
npm run check:release
npm run preview
```

Open the loopback URL printed by Vite. Only `build/` is a distribution. A production
build reads the selected names and digests from `src/data/*.model.json` and includes
only the selected media, plus the static code gallery (`/code/` and project walkthroughs
for `aurelian`, `berth`, `gallery`, `pumpvault`, `saltline` and `dove`), `404.html`, `sitemap.xml`,
`robots.txt`, `/llms.txt`, `/examples-index.v1.json` and plain Markdown mirrors
(`/code.md`, `/code/<slug>.md`). The developer and agent guide lives at `/docs/` and
`/docs.md`. Each walkthrough's `#parts` section includes complete expandable Python
files, with file links in the JSON index. When a workshop holds more than 224 KB of
source, its longest files are linked on GitHub instead. A file that an excerpt quotes is
always printed. The Dove Wash links to its ride and gallery entry need
`GREENWARE_SITE_WORKSHOPS=1`. The Pump Vault covers the environment only.
The build checks every file against both the workshop index and the explicit list in
`scripts/excerpts.mjs`. Annotated excerpts also have line-range drift checks.

Inspect opens the featured model. In Gallery of Tides inspection, right-drag pans,
WASD flies, E/Q moves vertically and Shift speeds up travel. Play, Walk and Fly can
lock a desktop mouse. Escape releases it. Adjust sensitivity in Help. Touch uses
the on-screen controls. In the Pump Vault, tap Moves to expand the action pad.
On desktop use WASD to walk, Shift to run, Space to jump, J to strike, K to slam,
C to crouch, G to guard and T for the open-arm challenge.
The footer offers the film when staged. Large graphics modules
load on demand. The viewer tries a gzip stream first and can fall back to the regular
GLB. It checks the length and SHA-256 before decoding. Download links always supply
ordinary GLBs.

Open Model details for the draw calls and triangles submitted by each asset and
each render pass. Each object's draw total includes the main view, shadows and
reflections or other passes. The two breakdowns describe the same frame.
Expand GLB files to see separate single-pass estimates. Those rows count
every placement once, before instancing or culling. Their draw counts can differ
from the live frame. Shadow maps and reflections can submit geometry again.

By default (`GREENWARE_SITE_INDEX` unset or `0`), builds stay in private-preview mode
(`noindex, nofollow`, `X-Robots-Tag`, `Disallow: /`). Set `GREENWARE_SITE_INDEX=1` for
the indexable `https://greenware.dev` production build. That covers the gallery, the example library and
the Saltline, background crowd and Dove Wash pages, which are in the site map. The five original showcase GLBs
carry CC0-1.0 labels and Apache-2.0 code links. Dove Wash and the Saltline town and characters are CC0-1.0 too. Bane stays labeled as fan art of a
third-party character excluded from CC0-1.0 and Apache-2.0. His program is `example:bane`.

## Draw a character's shadow and reflection once

`src/character-passes.ts` merges any skinned character into two stand-ins that follow the same bones. One gives a single depth-only draw in the shadow map. The other gives a single flat-coloured draw in a second colour view, such as a wet-floor reflection. The main view keeps every full-quality piece. Cut-outs, blended or morphing pieces and pieces with a conflicting rest pose stay separate and draw as before.

```ts
const passes = characterPasses(model)
passes.camera(camera)                      // the main view sees the full pieces
passes.light(keyLight)                     // the shadow map sees the shadow stand-in
passes.reflect(observer, camera)           // before each reflection capture
// passes.dispose() restores the pieces.
```

Call `reflect` whenever the main camera's layers change. Check the result in Model details: the character's shadow map and reflection rows should each read 1 draw. `scripts/test-passes.mjs` checks vertex agreement under a pose, the layer routing and restore on a neutral test figure.

## The background crowd

`/crowd/` draws the [bystanders example](../examples/bystanders/README.md) with the code and the picture sheets in [tools/crowd](../tools/crowd/). Only the packed people and their places are staged. Run the example's commands from the repository root with `--people 1400`, then in `site/`:

```sh
node scripts/stage-crowd.mjs ../out/crowd/people.glb ../out/crowd/crowd.json
```

This writes two files to `public/models/` and their names and digests to `src/data/crowd.json`. Commit that record. If nothing changed, a rebuild on the same system gives the same two files and leaves the record as it is.

## Update a work

1. Keep the source build for revisions and engine import. Record its parameters and
   compare a matching camera before and after the edit.
2. Make a [viewer copy](../docs/runtime-optimization.md) from the full Greenware bundle.
   Supply the original GLB, the web output directory containing `report.json` and one
   of the six IDs above. For example, with the installed Python package and an Aurelian build:

   ```sh
   python -m greenware.optimize --bundle ../out/aurelian --out .local/web6 --omit-test
   node scripts/stage.mjs aurelian ../out/aurelian/aurelian.glb .local/web6
   ```

   The staging tool checks source and output hashes, decodes Meshopt and compares
   mesh attributes, joint order and animation samples. Keep the optimized GLB paired
   with its updated descriptor. Recheck the matching camera, navigation and action
   data under `src/data/` whenever a model's proportions or rig change.
3. Stage reviewed PNGs with `node scripts/pictures.mjs MARKS HALL BERTH ACTOR QUAY VAULT`.
   Each argument names a source folder. Use a separate render of the empty hall for
   `VAULT/empty-vault.png`. Its thumbnail also appears when the character is excluded. See [the still list](scripts/pictures.mjs)
   for input names. Use the 4:3 orbital framing for `BERTH/shot0.png` and the full-body
   front pose for `ACTOR/0000.png`. The mark folder also supplies `icon.svg`. FFmpeg needs WebP support.
   Run `python scripts/share_cards.py` from `site/` after staging the mark to build the
   1200 × 630 light share card. This media step uses Pillow, fontTools and Brotli with
   the local npm fonts. All seven pages share one JPEG and keep distinct metadata.
4. Stage a reviewed pair of 24 fps camera edits with
   `node scripts/film.mjs WIDE.mp4 TALL.mp4`. Use 1920 × 1080 and 1080 × 1920 H.264
   files with the same frame count and 48 kHz stereo AAC. The tool needs FFmpeg
   and ffprobe. It writes compressed copies and the local film selection. The
   [Aurelian camera](scripts/films/aurelian/) and [gallery camera](scripts/tidal_film.py)
   have separate paths for each framing. The launch check with `--require-film`
   expects the 820-frame edit. A character-free build omits both films because
   the launch edit includes the character.
5. Run the production build and inspect each changed shot. A GLB exposes its geometry,
   materials and action names. Python programs, build reports and author sidecars
   stay outside the viewing files. The runtime adds the water, sky and lighting.

## Rehearse installation copy locally

Keep `GREENWARE_SITE_RELEASED` unset for a private preview. Set it to `1` for a local
review of the post-publication installation steps. Use the same value when building,
checking release files and running the browser checks. The switch updates the install
dialog, code pages, Markdown, example index and agent instructions. It does not change
indexing or publish anything. Leave `GREENWARE_SITE_INDEX` unset for local reviews.
Verify both public links and an installation from the live package index before
deploying with release copy.

## Check the prepared site

From the checkout root, use a fresh identifier for each desktop and touch run.
The checkout Python environment needs Playwright and an installed Chromium browser.
Set `GREENWARE_CHROME` to its executable, then run the command for your shell.

**Windows · PowerShell 7**

```powershell
$python = (Resolve-Path .venv/Scripts/python.exe).Path
& $python scripts/one_at_a_time.py $python site/scripts/check_site.py review01
```

**macOS · zsh** and **Linux · bash**

```sh
python="$PWD/.venv/bin/python"
"$python" scripts/one_at_a_time.py "$python" site/scripts/check_site.py review01
```

Review the images and request logs under `site/.local/qa/review01/`. The checks cover
initial loading, both film choices, file downloads, library membership and search,
the two hull builds and interactions in each viewer. For a local Cloudflare rehearsal,
run from `site/` with the locked dependencies.

```sh
node node_modules/cf/bin/cf deploy build --dry-run
npm run check:release -- --cloudflare --require-film
```

The last command verifies the static file list, unpacks all six model streams, checks
their structure and counts, checks both film digests and compares every prepared
Cloudflare asset byte for byte. A dry run does not publish. Keep the repository links
and install copy accurate for the release stage. Public access, domain changes, package
publication and uploading the films are separate release decisions.
