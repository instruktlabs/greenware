# Using Greenware and its examples

## Software

Greenware’s core software, including the Python example programs except [`examples/bane/`](examples/bane/README.md), is available under the [Apache License, Version 2.0](LICENSE). Keep the [notice](NOTICE) with redistributions as applicable. You can build commercial games with Greenware. The code license does not set the license for the original art you create.

## Blender add-on

The optional [Blender add-on](importers/greenware-blender/README.md) is distributed under the [GNU General Public License, version 3 or later](https://www.gnu.org/licenses/gpl-3.0.html). Its ZIP contains the Python source and the [license text](GPL-3.0.txt). Greenware distributions list `Apache-2.0 AND GPL-3.0-or-later AND MIT AND LicenseRef-Bane-No-License`. MIT covers bundled components such as the example search model. `LicenseRef-Bane-No-License` marks the program in `examples/bane/`, for which no license is given (see the exclusions below). Each component retains its own terms. Install it through Blender only if you want to work with Greenware deliveries there. Creating an asset, rendering its preview and exporting its GLB require neither Blender nor the add-on.

## Showcase art

We dedicate our rights in the following original 3D assets, including their original geometry, material maps and optimized GLB versions, under [CC0 1.0 Universal](CC0-1.0.txt).

| Asset | What the dedication covers |
| --- | --- |
| Aurelian | The six-arch and three-arch versions of the ship |
| Meridian Anchorage | The orbital berth and its original structures |
| Gallery of Tides | The observatory, sculptures, clock and original decoration |
| The Pump Vault | The underground environment, walkways and machinery |
| Dove Wash | The dry and rainy desert, its road, rock and plants, the culvert, the steel bridge and the Kestrel motorcycle |
| Saltline | The town, harbour and street assets, and the characters Redline and Afterglow with their clothing |
| Aurora Pass | The mountain station with its platform, furniture, snow, larch and Milo the porter |
| Frostwater | The lake shore, cirque, footbridge, trees and reeds |
| Ridge Lake | The hillside, lake, trail refuge and spruce |
| Pipit, Walking surveyor and Trail stop bench | The mail truck, the field worker and the bench |
| Solid edges | The portable work light and the visitor station |
| Bystanders | The twelve background people and their clothes |

You can copy, modify, combine, sell or redistribute this art without credit. If you want to credit the project, “Made with Greenware by Instrukt Labs” is welcome.

**Exclusions.** Bane and other third-party characters, supplied references, brand marks including the Sprout logo and the cast emblem of it in `examples/mark/`, and the presentation films and audio are outside this dedication. Bane is fan art of a third-party character. His model and the program in `examples/bane/` are also outside the Apache License, and we claim no license over them. It is not affiliated with or endorsed by the character’s owner, and the rights in the character belong to its owner. The character is separate from the Pump Vault environment and from Dove Wash, where the site can show him as the rider. A screenshot or movie containing the character does not become CC0 through the environment. We cannot grant permissions over another party’s rights. See the [CC0 summary](https://creativecommons.org/publicdomain/zero/1.0/).

## Generated pictures

The two sheets in [`tools/crowd/pictures/`](tools/crowd/pictures/README.md) hold faces of invented adults and the fronts of eight garments. An image generator made them from written prompts. The JSON file beside each sheet has the prompt. We dedicate any rights we have in them under [CC0 1.0 Universal](CC0-1.0.txt).

## Bundled components

Third-party components keep their own terms. Check the files that accompany the corresponding distribution.

- The engine resource archive includes Three.js with its MIT text in `node_modules/three/LICENSE` and the [Mapbox Earcut notice](importers/greenware-three/THIRD_PARTY_NOTICES.txt).
- The meshoptimizer archive carries its MIT license in `package/LICENSE.md`. This also covers the packaged decoder.
- The example search carries the word vectors of [blink-8M-int8](https://huggingface.co/minishlab/blink-8M-int8) by Minish in `greenware/examples/blink.zip`, with their MIT text in `LICENSE.txt` inside it.
- The [native notice index](src/greenware/notices/native.md) links the Rust and dependency inventory to the archived texts. The native extension is optional.
- The site lists font and viewer credits in `/identity/notices.txt`. Engine applications and their SDKs have their own terms.
- The separate Blender add-on uses Blender's Python API. Consult the [Blender license FAQ](https://www.blender.org/support/faq/) before distributing that add-on. The downloadable models can be used independently of the add-on.
- The walk ranges in `greenware.motion.review` are 30 numbers worked out from [3D gait recordings of 138 able-bodied
  adults](https://doi.org/10.6084/m9.figshare.24192480.v1) by Van Criekinge and others, under CC0 1.0. Greenware contains
  none of the recordings.
- The body shares in `BODY_PARTS` in the same file are published measurements (Winter, after Dempster 1955), cited as facts.

Review the notices in the actual package and engine exports before distribution.

## Packages installed with Greenware

Greenware's own packages do not contain the libraries below. Pip or uv installs them as separate packages, each with its own terms and license texts. The GLB files you export are data and contain none of them.

For Greenware 0.1.8 we read the license files of the Windows packages in `uv.lock`. These include parts under the Mozilla Public License or the GNU LGPL or GPL:

| Package | Installed | Terms |
| --- | --- | --- |
| `opencv-python-headless` | Always | Apache 2.0. It includes FFmpeg under LGPL 2.1. The macOS and Linux packages include more libraries. See `cv2/LICENSE-3RD-PARTY.txt`. |
| `shapely` | Always | BSD 3-Clause. It includes GEOS under LGPL 2.1. See `LICENSE_GEOS`. |
| `certifi` | Always | MPL 2.0 |
| `pywin32` | On Windows | Several licenses. Its `adodbapi` module is under LGPL 2.1. |
| `cadquery-ocp-novtk` | With the `solids` extra | Apache 2.0. It includes Open CASCADE Technology under LGPL 2.1 with the Open CASCADE exception, and other libraries listed in its `THIRD-PARTY-NOTICES.txt`. |
| `libigl` | With the `skin` extra | MPL 2.0. The package also carries the GPL 3.0 text, and marks its `igl.copyleft` and `igl.triangle` modules as copyleft or restricted. Greenware does not import those modules. Read their terms before you use them yourself. |

`numpy` and `scipy` include the GCC runtime library, under GPL 3.0 with the GCC Runtime Library Exception. `pillow` and `cadquery-ocp-novtk` include FreeType, which you can use under the FreeType License instead of the GPL.

Greenware's exact solids make use of Open CASCADE Technology.

If you only use Greenware on your own machine, you do not pass these files on. If you share them, for example in a container image or a packaged app, keep their license files and follow their terms. The LGPL has rules about offering the library's source and letting people replace the library. Packages differ by system and version, so read the texts in the copy you share. The source for `cadquery-ocp-novtk` is listed in its `CORRESPONDING-SOURCE.txt`.
