# Greenware

Greenware is open source. [Browse the source on GitHub](https://github.com/instruktlabs/greenware) · [Report an issue](https://github.com/instruktlabs/greenware/issues) · [Contribute a change](https://github.com/instruktlabs/greenware/blob/main/CONTRIBUTING.md)

<p>
  <a href="https://raw.githubusercontent.com/instruktlabs/greenware/main/docs/showcase/aurelian-bow.webp"><img width="32%" alt="The open arches of Aurelian above the sunlit edge of a planet" src="https://raw.githubusercontent.com/instruktlabs/greenware/main/docs/showcase/aurelian-bow.webp"></a>
  <a href="https://raw.githubusercontent.com/instruktlabs/greenware/main/docs/showcase/meridian-anchorage.webp"><img width="32%" alt="Aurelian docked inside Meridian Anchorage above an ocean planet" src="https://raw.githubusercontent.com/instruktlabs/greenware/main/docs/showcase/meridian-anchorage.webp"></a>
  <a href="https://raw.githubusercontent.com/instruktlabs/greenware/main/docs/showcase/tides-floor.webp"><img width="32%" alt="Carved lions flank the brass tide clock beneath the painted vault of Gallery of Tides" src="https://raw.githubusercontent.com/instruktlabs/greenware/main/docs/showcase/tides-floor.webp"></a><br>
  <a href="https://raw.githubusercontent.com/instruktlabs/greenware/main/docs/showcase/vault-causeway.webp"><img width="32%" alt="Bane stands with arms outstretched in the Pump Vault (fan art)" src="https://raw.githubusercontent.com/instruktlabs/greenware/main/docs/showcase/vault-causeway.webp"></a>
  <a href="https://raw.githubusercontent.com/instruktlabs/greenware/main/docs/showcase/saltline-harbour.webp"><img width="32%" alt="Redline and Afterglow face off on the terraced high street of Saltline above the harbour" src="https://raw.githubusercontent.com/instruktlabs/greenware/main/docs/showcase/saltline-harbour.webp"></a>
  <a href="https://raw.githubusercontent.com/instruktlabs/greenware/main/docs/showcase/dove-wash.webp"><img width="32%" alt="Joshua trees, eroded rock and a concrete road culvert across Dove Wash" src="https://raw.githubusercontent.com/instruktlabs/greenware/main/docs/showcase/dove-wash.webp"></a>
</p>

Build a 3D game asset in Python, then change one dimension and rebuild it. A longer bench can move its supports, collision and sitting points together. Keep the editable program in Git and deliver the GLB and game data to the project.

## Try a revision

Use a fresh virtual environment with Python 3.11 or later, a working WebGPU graphics driver and an empty project folder. No game editor is needed for this example.

```sh
python -m pip install greenware
greenware discover --capabilities
greenware examples --copy example:trailstop/bench --out programs
greenware build --program programs/trailstop/bench.gw.py --out first
greenware build --program programs/trailstop/bench.gw.py --params '{"width":1.8}' --out wider
greenware check --bundle wider/bench --against first/bench
greenware measure --bundle wider/bench --contacts
```

Compare `first/bench/sheet.png` with `wider/bench/sheet.png`. Check the gaps between boards and the position of each support. Open `programs/trailstop/bench.gw.py` to see how one dimension drives the model.

## Take it further

- [Browse editable examples](https://github.com/instruktlabs/greenware/tree/main/examples) including a vaulted observatory and a starship.
- [Select an importer](https://github.com/instruktlabs/greenware/blob/main/docs/engines.md) for three.js, Godot, Roblox Studio, Blender, Unity or Unreal. Rehearse an update in a copy of your game and check your edits after reopening it.
- [Connect an agent](https://github.com/instruktlabs/greenware/blob/main/docs/workspaces.md) or use the Python SDK and CLI directly. Review unfamiliar Python programs before running them.
- [Check your platform and optional dependencies](https://github.com/instruktlabs/greenware/blob/main/docs/installation.md). Compatible native wheels include the accelerator. The portable wheel uses Python implementations.

Bane in the Pump Vault is fan art of a third-party character, not affiliated with or endorsed by its owner. His model and his program, which this package includes as `example:bane`, are excluded from the CC0 art dedication and from the Apache-2.0 license. No license is claimed or given for them.

[Contributions are welcome](https://github.com/instruktlabs/greenware/blob/main/CONTRIBUTING.md). The core uses Apache 2.0. The bundled Blender add-on uses GPL-3.0-or-later. See [licenses and art exclusions](https://github.com/instruktlabs/greenware/blob/main/LICENSING.md).

Made by Instrukt Labs.
