// Build-time static page, Markdown mirror, SEO metadata and machine-readable index generator.
// Every source excerpt is extracted from the explicit allowlist in excerpts.mjs with drift checks.
import { readFileSync, statSync } from 'node:fs'
import path from 'node:path'
import { ORIGIN, unreleased } from './variant.mjs'
import {
  ALLOWLIST,
  EXAMPLES_ROOT,
  SITE_ROOT,
  escapeHtml,
  extractExcerpt,
  resolveAllowedExample,
  highlightPythonLine,
  readExampleIndex,
  shownExamples,
} from './excerpts.mjs'
import { workshopMode } from './workshops.mjs'

// Resolve once at build time. Visitors never need a request to PyPI.
const project = readFileSync(path.join(SITE_ROOT, '..', 'pyproject.toml'), 'utf8')
const version = project.match(/^\[project\]\s+name\s*=\s*"greenware"\s+version\s*=\s*"(\d+\.\d+\.\d+)"/m)?.[1]
if (!version) throw new Error('Expected a Greenware release version in pyproject.toml')
export const waiting = unreleased(version)
const packaged = row => !waiting.includes(row.entry.split('/')[0])
/** The copy command for an example, or its folder on GitHub while the version on PyPI lacks it. */
const alternative = id => {
  const folder = id.replace('example:', '').split('/')[0]
  return waiting.includes(folder) ? { url: `${REPO_BLOB.replace('/blob/', '/tree/')}examples/${folder}` }
    : { command: `greenware examples --copy ${id} --out programs` }
}
/** The command that copies an example, or nothing while the version on PyPI lacks it. */
const copyCommand = row => packaged(row) ? `greenware examples --copy ${row.id} --out programs` : null
/** The same words as src/availability.ts. */
export const WAITING_NOTE = 'This example comes with the next Greenware release. Until then, read or download it on GitHub.'
/** Dove Wash and its gallery entries are only in builds that hold the reviewed workshops. */
const withDove = () => workshopMode() || process.env.GREENWARE_LOCAL_STUDIES === '1'
/** A page prints about as much source as the longest of the first four. The rest opens on GitHub. */
export const MOST_SOURCE = 224 * 1024

export const REPO_URL = 'https://github.com/instruktlabs/greenware'
export const REPO_BLOB = `${REPO_URL}/blob/main/`
export const REPO_TREE = `${REPO_URL}/tree/main/`
export const CONTRIBUTE_URL = `${REPO_BLOB}CONTRIBUTING.md`
export const LICENSE_CODE_URL = 'https://www.apache.org/licenses/LICENSE-2.0'
export const LICENSE_ART_URL = 'https://creativecommons.org/publicdomain/zero/1.0/'

export const BANE_NOTICE =
  'Fan art of a third-party character, not affiliated with or endorsed by its owner. Excluded from CC0-1.0 and Apache-2.0.'

const ICON_PATHS = {
  left: 'M15 5l-7 7 7 7',
  right: 'M9 5l7 7-7 7',
  up: 'M5 19 19 5M6 5h13v13',
  down: 'm5 5 14 14M6 19h13V6',
  arrow: 'M3 12h18m-8-8 8 8-8 8',
  close: 'M5 5l14 14M5 19 19 5',
  expand: 'M9 4H4v5m11-5h5v5M4 15v5h5m11-5v5h-5',
  switch: 'M3 8h17l-4-4m5 12H4l4 4',
  pause: 'M8 5v14m8-14v14',
  play: 'M6 4v16l13-8Z',
  code: 'M7 7l-5 5 5 5M17 7l5 5-5 5M14 4l-4 16',
  grid: 'M3 3h7v7H3zM14 3h7v7h-7zM3 14h7v7H3zM14 14h7v7h-7z',
  search: 'M17 10a7 7 0 1 1-14 0 7 7 0 1 1 14 0m-2 5 6 6',
  copy: 'M8 8h12v13H8zM4 16V3h11',
  reset: 'M3 10a9 9 0 1 1 1 7M3 4v6h6',
  check: 'M3 13l6 6L21 5',
  sound: 'M3 9h4l6-5v16l-6-5H3zm13 0q3 3 0 6m3-9q6 6 0 12',
  help: 'M8 9q.5-4 4.5-4T16 9c0 3-4 3-4 6m0 3v1',
  chart: 'M4 20V10m8 10V4m8 16v-7',
}

export function svgIcon(name) {
  const d = ICON_PATHS[name]
  if (!d) throw Error(`Unknown icon: ${name}`)
  return `<svg aria-hidden="true" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.65" stroke-linejoin="round" stroke-linecap="round"><path d="${d}"/></svg>`
}

const NUMBERS = ['no', 'one', 'two', 'three', 'four', 'five', 'six', 'seven', 'eight', 'nine', 'ten', 'eleven', 'twelve']
function spelled(n, capital = false) {
  const word = NUMBERS[n] ?? String(n)
  return capital ? word[0].toUpperCase() + word.slice(1) : word
}

export function formatNumber(n) {
  return Number(n).toLocaleString('en-US')
}

export function formatMb(bytes) {
  return (Number(bytes) / 1e6).toFixed(2) + ' MB'
}

export function formatAnnotationLines(note) {
  if (note.range) {
    const [a, b] = note.range
    return a === b ? `L${a}` : `L${a}\u2013L${b}`
  }
  return note.lines.map(n => `L${n}`).join(', ')
}

export function readModelData(siteRoot = SITE_ROOT) {
  const keys = ['tides', 'aurelian', 'sparse', 'dock', 'vault', 'figure', 'saltline', 'redline', 'afterglow', 'wash', 'runoff']
  const models = {}
  for (const key of keys) {
    models[key] = JSON.parse(readFileSync(path.join(siteRoot, 'src', 'data', `${key}.model.json`), 'utf8'))
  }
  return models
}

// Our own games. Name only what Greenware makes in each one, and use a picture that shows it.
export const GAMES = [
  { title: 'Ski Sim', still: 'ski-sim', engine: 'three.js',
    alt: 'A skier in purple and teal crosses both skis in the air above snowy trees and a chairlift',
    made: 'The skier, gear, trees and chairlifts are made with Greenware.', url: 'https://skisim.app/', link: 'Play Ski Sim' },
  { title: 'Rough House', still: 'rough-house', engine: 'three.js',
    alt: 'Two kickboxers face each other in a dark arena, with lit stairs and a crowd behind the cage',
    made: 'The fighters, the arena and the crowd start as Greenware programs.', url: 'https://roughhouse.app/', link: 'Play Rough House' },
  { title: 'Sperm Whale Simulator', still: 'sperm-whale', engine: 'Godot',
    alt: 'A sperm whale breaches in front of a green volcanic island',
    made: 'The sharks, rays, fish and small squid the whale meets are made with Greenware. So are the boats.', url: 'https://spermwhalesim.com/', link: 'Visit the game site' },
  { title: 'OBJEKT 62', still: 'objekt-62', engine: 'Godot',
    alt: 'Hundreds of machines, lamps and pylons spread across a desert around a grounded ship',
    made: 'The ship, the suit, the weapons and the machines you build are made with Greenware.', status: 'New version in development' },
  { title: 'Plow Empire', still: 'plow-empire', engine: 'Roblox',
    alt: 'Two big trucks with toothy red plows push snow down a street of snow-covered houses',
    made: 'The trucks, the houses, Main Street and the treasures under the snow are made with Greenware.', url: 'https://www.roblox.com/games/118721943312255/Plow-Empire', link: 'Play on Roblox' },
  { title: 'Mongu World', still: 'mongu-world', engine: 'Terrakotta',
    alt: 'Round orange creatures sit on clay and thatch letters that spell Mongu World in a green valley',
    made: 'The villages, the wildlife and the title you can climb are made with Greenware.' },
]

// What the newest release adds. Rewrite it for each release. `doc` is a file in docs/, `page` a page of this site.
export const NEWS = {
  version: '0.1.8',
  items: [
    { title: 'A crowd of different people', page: '/crowd/', link: 'See the crowd',
      text: 'Make many people from one figure, each with their own build, face and clothes. Draw hundreds of them at once.' },
    { title: 'Walks and carried things', doc: 'walking-and-holding.md', experimental: true,
      text: 'Write a walk that fits a figure\u2019s own legs. Keep both hands on a pole, a crate or a bat.' },
    { title: 'Motion you can measure', doc: 'motion-checks.md', experimental: true,
      text: 'Find feet that slide, joints that catch and jumps that float before the clip reaches your game.' },
    { title: 'Props that break', doc: 'broken-pieces.md', experimental: true,
      text: 'Snap a plank, crack a pillar or split a casting into two pieces that fit each other.' },
    { title: 'Doors that clear, colliders that fit', doc: 'fit-checks.md', experimental: true,
      text: 'Check a door through its whole swing. Compare contact shapes with the surface you see.' },
    { title: 'A whole folder at once', doc: 'authoring.md#build-a-folder-of-programs', experimental: true,
      text: 'Build many programs in one call. One that fails does not stop the rest.' },
  ],
  before: { text: 'Do your models use normal maps? Their direction changed in this version.',
    doc: 'upgrading.md#from-017-or-earlier-to-018', link: 'Read the upgrade notes' },
}

export const PLATFORM_MATRIX = Object.freeze([
  {
    target: 'three.js (Chrome / Chromium)',
    windows: 'Yes',
    macos: 'Yes',
    linux: 'Yes',
    verifiedOn: ['Windows', 'Linux'],
    note: 'Browser runtime and Playwright comparison.',
  },
  {
    target: 'Godot',
    windows: 'Yes',
    macos: 'Yes',
    linux: 'Yes',
    verifiedOn: ['Windows', 'Linux'],
    note: 'Editor add-on and keyed scene updates.',
  },
  {
    target: 'Blender',
    windows: 'Yes',
    macos: 'Yes (Apple Silicon for current releases)',
    linux: 'Yes',
    verifiedOn: ['Windows', 'Linux'],
    note: 'Add-on ZIP for assets, rigs and collections.',
  },
  {
    target: 'Unity',
    windows: 'Yes',
    macos: 'Yes',
    linux: 'Yes (supported Ubuntu releases)',
    verifiedOn: ['Windows'],
    note: 'Local editor package with glTFast.',
  },
  {
    target: 'Unreal',
    windows: 'Yes',
    macos: 'Yes',
    linux: 'Yes (Epic Linux download or source build)',
    verifiedOn: ['Windows'],
    note: 'Editor Python helper for assets and instanced maps.',
  },
  {
    target: 'Roblox Studio',
    windows: 'Yes',
    macos: 'Yes',
    linux: 'No',
    verifiedOn: ['Windows'],
    note: 'Separate local editable-model workflow; not available on Linux.',
  },
  {
    target: 's&box',
    windows: 'Yes',
    macos: 'No',
    linux: 'Untested by Greenware',
    verifiedOn: ['Windows'],
    note: 'Static ModelDoc export runs on any OS; editor compile check is Windows-verified.',
  },
])

export const WALKTHROUGH_SPECS = Object.freeze([
  {
    slug: 'aurelian',
    exampleId: 'example:aurelian',
    workshop: 'aurelian',
    title: 'Aurelian',
    headline: 'Redraw the hull. <em>Keep the ship.</em>',
    overline: 'Spacecraft · 1,873 m open-frame ship',
    summary:
      'One parameter reshapes the side galleries of a 1,873-metre starship, refits every arch foot to the curved hull and mirrors both halves automatically.',
    seoDescription:
      'Annotated Python walkthrough for Aurelian: change arches from 6 to 3, compare fixed-camera triangle counts, inspect mirrored construction and copy the CLI commands.',
    still: 'aurelian-1600',
    stillWidth: 1350,
    stillHeight: 780,
    srcset: ['aurelian-800', 'aurelian-1600'],
    stillAlt: 'Aurelian, an ivory open-frame starship with arched galleries above a blue planet',
    stillCaption: 'Aurelian in Meridian orbit. Six transverse arches line each side of the open hull.',
    liveLinks: [
      { label: 'Inspect in 3D', href: '/#view/aurelian/inspect', primary: true },
      { label: 'Fly from Meridian Station', href: '/#view/aurelian/play' },
      { label: 'Live 3 vs 6 arch toggle', href: '/#how' },
    ],
    modelKeys: [
      { key: 'aurelian', label: 'Aurelian · six arches', download: 'aurelian.glb' },
      { key: 'sparse', label: 'Aurelian · three arches', download: 'aurelian-three.glb' },
    ],
    edit: {
      heading: 'Change arches from 6 to 3',
      parameter: 'arches',
      location: 'examples/aurelian/aurelian.gw.py (L11, L15)',
      originalLabel: 'Original · arches = 6',
      originalDetail:
        'Six transverse bays line each flank from station 323 to 1568, pairing narrower flanges with closer sky openings along the promenade.',
      changedLabel: 'Changed · arches = 3',
      changedDetail:
        'Three stations span the same bow-to-stern length. Wider sky bays open through the hull while each arch foot flares and clamps to meet the curved sheer without self-folding.',
      fixed: [
        'Overall 1,873 m hull length and bow-at-negative-Y coordinate frame.',
        'Dorsal, keel and outrigger loft tables in hull.py.',
        'Both end-arch anchor stations (323 and 1568) and their named castings.',
        'The stern corona ring, upper skyline terraces, observatory and running beacons.',
        'Exact port/starboard reflection of vertices, normals and reversed triangle winding.',
      ],
      commands: [
        { label: 'Copy the workshop', cmd: 'greenware examples --copy example:aurelian --out programs' },
        { label: 'Build six arches (default)', cmd: 'greenware build --program programs/aurelian/aurelian.gw.py --out out/six' },
        { label: 'Build three arches', cmd: 'greenware build --program programs/aurelian/aurelian.gw.py --params \'{"arches":3}\' --out out/three' },
        { label: 'Verify bundle compatibility and structural diff', cmd: 'greenware check --bundle out/three/aurelian --against out/six/aurelian' },
      ],
    },
    requirements: [
      'Base Greenware package (Python 3.11+ and NumPy) with a WebGPU-capable graphics driver for previews.',
      'No optional solids or skin extras required.',
      'Put Node.js on PATH only if you run optional mesh compression or far-level reduction.',
    ],
    viewerNote: 'The GLB holds the ship. Atmosphere, engine light trails and flight controls belong to the viewer. Copy example:berth for the orbital dry dock.',
    filesOverview: [
      ['aurelian.gw.py', 'Entry point, declared parameters and top-level assembly.'],
      ['transoms.py', 'Arch stations (BAYS), flare clamping and curved flange geometry.'],
      ['hull.py', 'Monotone Hermite hull curves for dorsal, keel and outrigger spars.'],
      ['shipyard.py', 'Press helper that mirrors geometry, normals and winding across X = 0.'],
      ['corona.py', 'Stern ring and propulsion housing.'],
      ['city.py', 'Upper skyline terraces and observatory superstructure.'],
      ['enamel.py', 'Shared ceramic, gold, cobalt, steel and glass material recipes.'],
      ['signals.py', 'Running lights and navigation beacons.'],
      ['README.md', 'Build commands and module map for local editing.'],
    ],
    excerpts: [
      {
        title: 'Declare the parameter and assemble the ship',
        file: 'aurelian/aurelian.gw.py',
        start: 11,
        end: 32,
        firstLine: 'arches = 6',
        lastLine: 'return assemble(p.beacons, p.arches).asset("aurelian", palette(p.detail))',
        mustContain: ['arches = 6', 'declare.whole(arches, 3, 6', 'gallery(pattern, count)', 'def build(p):'],
        highlight: [11, 15, 22],
        summary: 'One declared whole-number parameter controls how many arch stations span each flank while leaving hull spars, stern and skyline untouched.',
        annotations: [
          { lines: [11, 15], text: 'arches defaults to 6 and accepts any whole number from 3 to 6 via CLI --params or source edit.' },
          { lines: [20, 22], text: 'Press() collects one half of the ship; gallery(pattern, count) generates the arch stations along that half.' },
          { range: [23, 27], text: 'stern(), capital(), observatory() and signals() do not depend on count, so the stern and skyline stay fixed.' },
        ],
      },
      {
        title: 'Refit arch spacing and foot flare to the curved hull',
        file: 'aurelian/transoms.py',
        start: 8,
        end: 10,
        firstLine: '# Each entry is the foot station, breadth near the hull, thickness and rake.',
        lastLine: '(1130, 115, 10.8, 29), (1388, 92, 12., 21), (1568, 61, 13., 16))',
        mustContain: ['BAYS = ((323, 42, 3.8, 11)', '(1568, 61, 13., 16))'],
        highlight: [9, 10],
        summary: 'BAYS records the six original shipwright stations (station, breadth, thickness, rake) that gallery() resamples.',
        annotations: [
          { range: [9, 10], text: 'Endpoints 323 and 1568 anchor the first and last bays for every count from 3 to 6.' },
        ],
      },
      {
        title: 'Interpolate stations and clamp wide flanges',
        file: 'aurelian/transoms.py',
        start: 69,
        end: 85,
        firstLine: 'def gallery(j, count=6):',
        lastLine: 'bend(j,station-20,reach*.58,w*.62,rake*.56,True)',
        mustContain: ['np.linspace(0, len(rows)-1, count)', 'reach = min(reach*6/count', 'bend(j,station,reach,w,rake)'],
        highlight: [76, 81, 82],
        summary: 'When fewer arches span the hull, gallery() widens each foot proportionally while clamping flare so flanges never fold back near the aft curve.',
        annotations: [
          { range: [76, 78], text: 'np.linspace(0, 5, count) preserves both end indices so integer casting names at the ends stay addressable.' },
          { range: [81, 82], text: 'reach and thickness scale smoothly as count drops from 6 to 3, keeping structural mass balanced.' },
        ],
      },
      {
        title: 'Mirror finished geometry, normals and triangle winding',
        file: 'aurelian/shipyard.py',
        start: 183,
        end: 201,
        firstLine: '@staticmethod',
        lastLine: 'return a',
        mustContain: ['mirror = np.array([-1., 1., 1.])', 'f[:, ::-1]+len(p)', 'a.part(mesh(p, t, normals=n'],
        highlight: [190, 191, 199],
        summary: 'Press.pair() mirrors finished vertices and normals across X = 0 and reverses triangle winding on the opposite side before registering named parts.',
        annotations: [
          { range: [190, 191], text: 'Reflecting X flips handedness, so f[:, ::-1] reverses triangle winding while n * mirror preserves outward normals.' },
          { range: [198, 200], text: 'Each casting emits a named part and material role so downstream game importers track edits reliably.' },
        ],
      },
    ],
  },
  {
    slug: 'berth',
    exampleId: 'example:berth',
    workshop: 'berth',
    title: 'Meridian Anchorage',
    headline: 'Move a gate. <em>Keep the lane clear.</em>',
    overline: 'Scene · Orbital dry dock & six-gate corridor',
    summary:
      'Seven reusable Python models instance into 30 orbital placements driven by one coordinate table, checked by a CPU-only clearance and solid-contact audit.',
    seoDescription:
      'Annotated Python walkthrough for Meridian Anchorage: edit dock cradles, departure gates and relays in channel.py and verify launch clearances with inspection.py.',
    still: 'gate-960',
    stillWidth: 960,
    stillHeight: 555,
    srcset: ['gate-960'],
    stillAlt: 'Meridian Anchorage orbital dry dock and illuminated navigation rings along the launch lane',
    stillCaption: 'Meridian Anchorage: five dry-dock cradles, twin quays, service station and six traversal rings.',
    liveLinks: [
      { label: 'Fly the departure lane', href: '/#view/aurelian/play', primary: true },
      { label: 'Inspect Meridian Station', href: '/#view/aurelian/inspect/Meridian%20Station' },
      { label: 'See Aurelian hull code', href: '/code/aurelian/' },
    ],
    modelKeys: [
      { key: 'dock', label: 'Meridian Anchorage', download: 'meridian-anchorage.glb' },
    ],
    edit: {
      heading: 'Shift a navigation gate or cradle station in channel.py',
      parameter: 'GATES / RIBS / OUTPOSTS',
      location: 'examples/berth/channel.py (L5\u2013L19, L44\u2013L56)',
      originalLabel: 'Original · 6 gates along -Y to -32,790 m',
      originalDetail:
        'Five cradle stations (RIBS) frame the dry dock around Y = 0 while six navigation rings (GATES) and paired channel marks guide departure out to 32.8 km.',
      changedLabel: 'Changed · edited gate coordinates or cradle spacing',
      changedDetail:
        'Editing GATES moves the placed crossing.gw.py rings, recalculates the midpoint channel markers() between consecutive gates and updates the exported JSON flight survey in lockstep.',
      fixed: [
        'Seven standalone .gw.py model definitions remain instanced across all 30 placements.',
        'Launch slot envelope (half-width 290 m, floor -260 m, clear aft to +1,090 m, free at -2,115 m).',
        'Minimum 940 m clear circular opening through every gate ring.',
        'Solid-contact attachment of both station jetties to the port quay with unobstructed landing pads.',
      ],
      commands: [
        { label: 'Copy the workshop', cmd: 'greenware examples --copy example:berth --out programs' },
        { label: 'Run CPU-only geometry & clearance audit', cmd: 'python -B programs/berth/inspection.py' },
        { label: 'Build the instanced scene', cmd: 'greenware build --program programs/berth/berth.scene.gw.py --out out/berth' },
        { label: 'Export matching flight survey JSON', cmd: 'python -B programs/berth/channel.py > out/berth/channel.json' },
      ],
    },
    requirements: [
      'Base Greenware package (Python 3.11+, NumPy, manifold3d for solid-contact inspection).',
      'inspection.py installs an audit hook that forbids drawing, subprocesses and sockets so geometry checks run CPU-only.',
      'WebGPU graphics driver needed only when drawing preview sheets.',
    ],
    viewerNote: 'The berth is a static orbital environment. Copy example:aurelian for the ship; the viewer supplies the planet, starfield and flight steering.',
    filesOverview: [
      ['berth.scene.gw.py', 'Scene assembly placing 7 instanced models at 30 keyed transforms.'],
      ['channel.py', 'Single source of truth for cradles, gates, markers, relays and JSON flight survey.'],
      ['inspection.py', 'CPU-only verifier for float32 normals, manifold contacts, jetties and launch clearances.'],
      ['saddle.gw.py / spine.gw.py', 'Dry-dock arch cradles and keel track.'],
      ['crossing.gw.py / pilot.gw.py', 'Navigation rings and paired solar channel marks.'],
      ['port.gw.py / viaduct.gw.py / relay.gw.py', 'Meridian Station, cargo quays and tracking relays.'],
      ['contact.py / pressworks.py / shipcoat.py / terminal.py', 'Shared framing, materials and structural helpers.'],
    ],
    excerpts: [
      {
        title: 'Place 30 keyed instances from 7 reusable models',
        file: 'berth/berth.scene.gw.py',
        start: 1,
        end: 14,
        firstLine: '"""Meridian Anchorage. Open dry dock, six channel gates and outer stations."""',
        lastLine: 'return scene',
        mustContain: ['from channel import placements, SUN', 'scene.place(scene.asset(name+".gw.py"), key=key, at=at, turn=yaw)'],
        highlight: [12, 13],
        summary: 'Each repeated model builds once and is placed by stable key so importers can instance meshes and update transforms cleanly.',
        annotations: [
          { lines: [3], text: 'Scene layout and lighting read from the exact same channel.py module used by the flight survey.' },
          { range: [12, 13], text: 'Every placement gets a deterministic key (cradle_1, gate_1, relay_1) for diffing and saved-scene updates.' },
        ],
      },
      {
        title: 'Define dock stations, gates and outposts in one table',
        file: 'berth/channel.py',
        start: 5,
        end: 20,
        firstLine: 'RIBS = (-760, -380, 0, 380, 760)',
        lastLine: 'SUN = (-.876, -.583, .391)',
        mustContain: ['RIBS = (-760, -380, 0, 380, 760)', 'GATES = (', 'OUTPOSTS = (', 'SUN ='],
        highlight: [5, 6, 7],
        summary: 'Metre-scale constants in +Z-up coordinates govern dock rib spacing, the six-gate departure arc and outlying tracking stations.',
        annotations: [
          { lines: [5], text: 'Five cradle stations spaced 380 m apart frame Aurelian’s 1,873 m hull.' },
          { range: [6, 13], text: 'Changing any (x, y, z) tuple moves the ring, its four corner beacons and the surrounding channel marks together.' },
        ],
      },
      {
        title: 'Generate keyed placements directly from the survey',
        file: 'berth/channel.py',
        start: 44,
        end: 56,
        firstLine: 'def placements():',
        lastLine: "yield 'relay', f'relay_{i+1}', (x, y, z), yaw",
        mustContain: ["yield 'spine', 'guideway'", "yield 'saddle', f'cradle_{i+1}'", "yield 'crossing', f'gate_{i+1}'"],
        highlight: [49, 50, 51, 52],
        summary: 'placements() yields (model, key, position, yaw) tuples consumed identically by berth.scene.gw.py and inspection.py.',
        annotations: [
          { range: [47, 48], text: 'One viaduct model serves both port and starboard quays via a 180-degree turn.' },
          { range: [49, 56], text: 'Cradles, gates, markers and relays are enumerated in order with stable keys.' },
        ],
      },
      {
        title: 'Verify clearances and solid contacts before drawing',
        file: 'berth/inspection.py',
        start: 125,
        end: 157,
        firstLine: 'def check(names):',
        lastLine: "print('Triangles stored',sum(t[1] for t in assets.values()),'drawn',drawn)",
        mustContain: ['landings(assets, rows)', "assert radius >= plan['clearRadius']", "assert highest < plan['dock']['floor']"],
        highlight: [131, 144, 151],
        summary: 'After any layout change, inspection.py proves that gate openings clear 940 m, dock steel stays beneath the launch slot and jetties touch the quay.',
        annotations: [
          { range: [130, 131], text: 'landings() checks manifold proximity so both station jetties attach cleanly while keeping pads empty.' },
          { range: [142, 145], text: 'Exact chord-distance math confirms every gate preserves its 940 m minimum radius.' },
          { range: [150, 152], text: 'Clips dock triangles against the launch slot to catch any part encroaching on the ship corridor.' },
        ],
      },
    ],
  },
  {
    slug: 'gallery',
    exampleId: 'example:gallery/tides',
    workshop: 'gallery',
    title: 'Gallery of Tides',
    headline: 'Stage the hall. <em>Share every survey.</em>',
    overline: 'Architecture · 18-model maritime observatory',
    summary:
      'Eighteen procedural Python models — 15 architectural pieces instanced into 126 structural placements plus 3 sculpted exhibit models — share one coordinate grid with zero external textures.',
    seoDescription:
      'Annotated Python walkthrough for Gallery of Tides: stage exhibits with declared choices, inspect the shared architectural survey and build reusable sculptures.',
    still: 'tides-1600',
    stillWidth: 1600,
    stillHeight: 1212,
    srcset: ['tides-800', 'tides-1600', 'tides-2304'],
    stillAlt: 'Brass armillary tide clock beneath a painted marble vault, flanked by two carved Carrara lions',
    stillCaption: 'Gallery of Tides. Every painting, stone glaze, marble lion and clock dial is generated in Python.',
    liveLinks: [
      { label: 'Inspect in 3D', href: '/#view/tides/inspect', primary: true },
      { label: 'Walk the observatory', href: '/#view/tides/play' },
      { label: 'Inspect celestial rings', href: '/#view/tides/inspect/Celestial%20rings' },
    ],
    modelKeys: [
      { key: 'tides', label: 'Gallery of Tides', download: 'gallery-of-tides.glb' },
    ],
    edit: {
      heading: 'Stage the collection with the exhibits parameter',
      parameter: 'exhibits',
      location: 'examples/gallery/tides.scene.gw.py (L6\u2013L9, L18\u2013L22)',
      originalLabel: 'Original · exhibits = "all"',
      originalDetail:
        'Populates all five central plinths with twin Carrara marble lions, twin bronze griffins and the six-ring armillary tide clock (131 total placements across 18 unique models).',
      changedLabel: 'Changed · exhibits = "lions" (or "statuary" / "none")',
      changedDetail:
        'Passing --params \'{"exhibits":"lions"}\' removes the griffins and clock while keeping both lions on their plinths; "none" leaves the bare vaulted hall and empty mounts. Each sculpture also builds standalone with runtime, mid or master detail.',
      fixed: [
        'All 126 architectural placements generated from 15 architectural models by survey.py (vault, arcades, pavilions, dais, balustrades, benches and bollards).',
        'Bay centres (-17.5 m to +17.5 m) and structural column axes (-21 m to +21 m).',
        'Procedural oil seascapes, vault painting, stone glazes and clock lettering with zero external image assets.',
        'Walking floor planes, stair rises and corner clearances verified by navigation.py.',
      ],
      commands: [
        { label: 'Copy the workshop', cmd: 'greenware examples --copy example:gallery/tides --out programs' },
        { label: 'Build full observatory (default)', cmd: 'greenware build --program programs/gallery/tides.scene.gw.py --out out/gallery-all' },
        { label: 'Build lions-only arrangement', cmd: 'greenware build --program programs/gallery/tides.scene.gw.py --params \'{"exhibits":"lions"}\' --out out/gallery-lions' },
        { label: 'Build one standalone runtime lion', cmd: 'greenware build --program programs/gallery/lion.gw.py --params \'{"detail":"runtime"}\' --out out/castings' },
      ],
    },
    requirements: [
      'Base Greenware package (Python 3.11+ and NumPy). All paintings, dials and textures are drawn procedurally — no image files, fonts or network access needed.',
      'gallery/audit.py and gallery/navigation.py run CPU-only with drawing disabled.',
      'WebGPU graphics driver required for preview sheets.',
    ],
    viewerNote: 'Greenware builds the architecture, sculptures and paintings. Sea surface, sky dome and walking controls belong to the viewer.',
    filesOverview: [
      ['tides.scene.gw.py', 'Top-level scene with declared exhibits parameter.'],
      ['tides.py', 'Shared bay rhythm (CENTERS, AXES), exhibit plinth coordinates and sculpture swatches.'],
      ['survey.py', 'Symmetric placement generator yielding 126 architectural instances from 15 models.'],
      ['lion.gw.py / griffin.gw.py / armillary.gw.py', 'Three standalone sculpted exhibit models with selectable detail levels.'],
      ['oils.py / canvases.gw.py / glazes.py / dial.py', 'Procedural oil paintings, stone finishes and astronomical dial engraving.'],
      ['navigation.py / audit.py', 'CPU-only walking clearance survey and export-precision geometry check.'],
    ],
    excerpts: [
      {
        title: 'Stage exhibits over one fixed architectural shell',
        file: 'gallery/tides.scene.gw.py',
        start: 1,
        end: 23,
        firstLine: '"""Gallery of Tides. Each arcade, column, pavilion and rib is authored once."""',
        lastLine: 'return scene',
        mustContain: ['declare.choice("all", ["none", "lions", "statuary", "all"]', 'for model, key, at, yaw in structures():', 'for model, key, at, yaw in EXHIBITS:'],
        highlight: [7, 19, 20, 21],
        summary: 'A four-way choice parameter toggles which sculptures occupy the plinths without duplicating or altering the surrounding hall.',
        annotations: [
          { range: [6, 9], text: 'declare.choice validates CLI and SDK overrides against the four named stages.' },
          { range: [16, 17], text: 'structures() places all 126 architectural instances identically across every variant.' },
          { range: [18, 22], text: 'EXHIBITS instances lion.gw.py and griffin.gw.py twice each with mirrored yaws, plus the central armillary clock.' },
        ],
      },
      {
        title: 'Share bay axes and plinth origins across modules',
        file: 'gallery/tides.py',
        start: 1,
        end: 20,
        firstLine: '"""Shared survey and stone shop for Gallery of Tides. All lengths are in metres."""',
        lastLine: ')',
        mustContain: ['CENTERS = (-17.5, -10.5, -3.5, 3.5, 10.5, 17.5)', 'EXHIBITS = (', '("armillary", "solar_clock", (0, 12, 3.60), 0)'],
        highlight: [3, 4, 14, 15],
        summary: 'Bay centres, column axes, framed seascape positions and sculpture mounts live in one coordinate module.',
        annotations: [
          { range: [3, 4], text: 'Six 7-metre bays define both the interior colonnade and exterior buttress rhythm.' },
          { range: [14, 20], text: 'Each exhibit lists its standalone asset name, stable key, plinth elevation and turn in degrees.' },
        ],
      },
      {
        title: 'Repeat arcades, pavilions and quay edges symmetrically',
        file: 'gallery/survey.py',
        start: 18,
        end: 42,
        firstLine: 'def structures():',
        lastLine: 'yield "rail", f"{long}_walk_{i+24}", (side*19.212, i, 0), 90',
        mustContain: ['yield from furniture()', 'for i, y in enumerate(CENTERS):', 'yield "pavilion", f"{short}_{suffix}"'],
        highlight: [20, 22, 31, 32],
        summary: 'One loop over (-1, 1) mirrors west/east aisles, north/south facades, four corner pavilions and every balustrade run.',
        annotations: [
          { range: [20, 23], text: 'Unique shells (basin, dais, canvases, vault, portico) sit at the origin while seven ribs span AXES.' },
          { range: [29, 36], text: 'Four corner pavilions, 12 arcades, 14 fluted columns and 14 buttresses instance from four source files (pavilion, arcade, order, buttress).' },
        ],
      },
    ],
  },
  {
    slug: 'pumpvault',
    exampleId: 'example:pumpvault',
    workshop: 'pumpvault',
    title: 'The Pump Vault',
    headline: 'Flip the spillways. <em>Keep every corridor clear.</em>',
    overline: 'Environment · Seven-bay underground pumping station',
    summary:
      'Seven six-metre masonry bays, grated rooflights, iron stair bridges and flywheel pumps instance into 66 placements from one survey that also drives navigation and camera-corridor checks.',
    seoDescription:
      'Annotated Python walkthrough for The Pump Vault environment: mirror spillways and overflow headers in survey.py and re-verify geometry, camera corridors and falling-water bounds with audit.py and navigation.py.',
    still: 'pump-960',
    stillWidth: 960,
    stillHeight: 540,
    srcset: ['pump-960'],
    stillAlt: 'Brick catenary arches, iron stair bridge, flywheel pumps and warm caged lamps inside the Pump Vault',
    stillCaption: 'The Pump Vault environment (examples/pumpvault/). Seven instanced bays over twin tidal channels.',
    liveLinks: [
      { label: 'Enter the Pump Vault', href: '/#view/bane/play', primary: true, requiresFigure: true },
    ],
    modelKeys: [
      { key: 'vault', label: 'The Pump Vault (environment)', download: 'pump-vault.glb' },
    ],
    fanArtCallout: {
      heading: 'Environment code · Separate third-party fan-art figure',
      body:
        'This walkthrough covers only the original Pump Vault environment (examples/pumpvault/): Apache-2.0 code and CC0-1.0 showcase art. In the interactive gallery scene, the masked character Bane appears separately. ' +
        BANE_NOTICE,
      alternativeId: 'example:bane',
      alternativeText: 'His program is a separate example, with the same notice. Walking surveyor (example:surveyor) is a smaller character to learn from first.',
    },
    edit: {
      heading: 'Mirror the spillways and end-bay overflows in survey.py',
      parameter: 'SPILLWAYS / OVERFLOWS',
      location: 'examples/pumpvault/survey.py (L7\u2013L8, L31\u2013L33)',
      originalLabel: 'Original · alternating east/west outlets & end headers',
      originalDetail:
        'SPILLWAYS = ((1, -18), (-1, -6), (1, 6), (-1, 18)) and OVERFLOWS = ((-1, -18), (1, 18)) pair four water outlets with four flywheel pumps and place broad head tanks on opposing end bays.',
      changedLabel: 'Changed · mirrored SPILLWAYS & OVERFLOWS tuples',
      changedDetail:
        'Setting SPILLWAYS = ((-1, -18), (1, -6), (-1, 6), (1, 18)) and OVERFLOWS = ((1, -18), (-1, 18)) swaps every outlet.gw.py with pump.gw.py, moves both header.gw.py tanks across the hall and updates falls and curtains in navigation.py — passing both audit.py (7 corridors, 0 conflicts) and navigation.py unchanged. (If you also relocate CROSSINGS, update the crossing route coordinates in navigation.py:check().)',
      fixed: [
        'Seven-bay 42 m nave envelope (66 placed instances from 11 models), eight catenary ribs (ARCHES) and north/south floodgates.',
        'All three crossing bays (-12, 0, +12 m), six iron stair bridges and overhead grated rooflights.',
        'All seven empty camera corridors verified conflict-free by audit.py and continuous step-height walkability verified by navigation.py.',
        'Shared metric UV frame (workshop.py) and procedural brick, stone and iron finishes (finishes.py).',
      ],
      commands: [
        { label: 'Copy the environment workshop', cmd: 'greenware examples --copy example:pumpvault --out programs' },
        { label: 'Audit geometry and camera boxes (CPU-only)', cmd: 'python -B programs/pumpvault/audit.py' },
        { label: 'Check walkable routes & export survey', cmd: 'python -B programs/pumpvault/navigation.py --out out/pumpvault/navigation.json' },
        { label: 'Build the Pump Vault environment', cmd: 'greenware build --program programs/pumpvault/pumpvault.scene.gw.py --out out/pumpvault' },
      ],
    },
    requirements: [
      'Base Greenware package (Python 3.11+ and NumPy). No external texture files required.',
      'pumpvault/audit.py and pumpvault/navigation.py run CPU-only.',
      'WebGPU graphics driver required for preview sheets.',
    ],
    viewerNote:
      'This program builds only the architectural environment and machinery. Animated water, spray, local lamp lights and the separate third-party fan-art character belong to the gallery viewer.',
    filesOverview: [
      ['pumpvault.scene.gw.py', 'Top-level scene assembling 11 instanced asset programs (66 placements).'],
      ['survey.py', 'Bay rhythm, crossings, spillways, overflows, lantern origins and structures().'],
      ['navigation.py', 'Walkable floors, six-tread stairs, obstruction rectangles, camera corridors, water bounds and lamp list.'],
      ['audit.py', 'CPU-only surface and corridor clearance verifier.'],
      ['masonry.py / machinery.py', 'Procedural arches, brick vaults, pipe galleries, pumps and floodgates.'],
      ['workshop.py / finishes.py', 'Metric UV frames and periodic surface finish fields.'],
      ['rib / vault / crown / causeway / gallery / bridge / pump / outlet / header / lantern / bulkhead (.gw.py)', '11 standalone reusable models.'],
    ],
    excerpts: [
      {
        title: 'Assemble the seven-bay environment from 11 models',
        file: 'pumpvault/pumpvault.scene.gw.py',
        start: 1,
        end: 13,
        firstLine: '"""The Pump Vault. Repeated stations, removable walls and fitted machinery."""',
        lastLine: 'return scene',
        mustContain: ['from survey import structures', 'scene.place(scene.asset(name+".gw.py"), key=key, at=at, turn=yaw)'],
        highlight: [11, 12],
        summary: 'The scene script stays 13 lines long: every transform and bay variant comes from survey.structures().',
        annotations: [
          { lines: [4], text: 'Imports only the local environment survey — zero character references or external data.' },
          { range: [11, 12], text: 'Each repeated rib, roof bay, bridge, pump and lantern shares one authored model file.' },
        ],
      },
      {
        title: 'Drive roof openings, bridges, spillways and pumps from one table',
        file: 'pumpvault/survey.py',
        start: 1,
        end: 37,
        firstLine: '"""Layout of an underground pumping station. Metres, Z up, nave runs south to north."""',
        lastLine: 'yield "bulkhead", "north" if d > 0 else "south", (0, 21*d, 0), 0 if d > 0 else 180',
        mustContain: ['BAYS = (-18, -12, -6, 0, 6, 12, 18)', 'CROSSINGS = (-12, 0, 12)', 'yield "crown" if light else "vault"', 'yield "outlet" if (d, y) in SPILLWAYS else "pump"'],
        highlight: [7, 8, 31, 32, 33],
        summary: 'SPILLWAYS and OVERFLOWS place water outlets and end-bay headers across non-crossing bays; CROSSINGS selects grated rooflights and stair bridges.',
        annotations: [
          { range: [7, 8], text: 'Flip the side signs in SPILLWAYS and OVERFLOWS to mirror water outlets and end-bay overflow headers across the hall.' },
          { range: [21, 22], text: 'A single boolean switches between crown.gw.py (open rooflight) and vault.gw.py (closed brick soffit).' },
          { range: [28, 33], text: 'Non-crossing bays receive either an outlet or flywheel pump plus optional overflow header without changing walkway footprints.' },
        ],
      },
      {
        title: 'Derive camera corridors, water falls and light shafts from survey.py',
        file: 'pumpvault/navigation.py',
        start: 51,
        end: 72,
        firstLine: 'return dict(',
        lastLine: ')',
        mustContain: ['corridors=[', 'for y in CROSSINGS', 'for d, y in SPILLWAYS', 'for d, y in OVERFLOWS', 'lamps=LANTERNS'],
        highlight: [65, 66, 67, 68, 71],
        summary: 'Because navigation.py imports the exact same survey tuples, falling-water endpoints, overflow curtains, camera corridors and lamp lights update automatically when you edit survey.py.',
        annotations: [
          { range: [56, 62], text: 'Seven empty camera boxes span the nave, raised side galleries and crossing bridges — audited conflict-free by audit.py.' },
          { range: [65, 71], text: 'Spillway falls, end-bay water curtains, overhead rooflight shafts and caged lamp origins stay aligned with geometry.' },
        ],
      },
    ],
  },
  {
    slug: 'saltline',
    exampleId: 'example:saltline',
    workshop: 'saltline',
    title: 'Saltline',
    headline: 'Swap a letter. <em>Change a house.</em>',
    overline: 'Scene · Seaside town and two characters',
    summary:
      'A list of letters places the houses of a hillside town. One file sets where all 328 pieces of the scene stand, from the café at the top of the street to the boats in the harbour.',
    seoDescription:
      'Annotated Python walkthrough for Saltline: place a town from one layout file, swap a house by changing a letter, and build two characters on one skeleton.',
    still: 'saltline-1600',
    stillWidth: 1600,
    stillHeight: 1200,
    srcset: ['saltline-800', 'saltline-1600'],
    stillAlt: 'Redline and Afterglow spar on a sunlit street that runs past cafés and terraced shops to a harbour with red cranes',
    stillCaption: 'Redline and Afterglow at the top of the high street. The terraces step down to the quay.',
    liveLinks: [
      { label: 'Play Saltline', href: '/saltline/', primary: true },
      { label: 'Inspect the town in 3D', href: '/gallery/#item/example%3Asaltline' },
    ],
    modelKeys: [
      { key: 'saltline', label: 'Saltline town', inspect: '/gallery/#item/example%3Asaltline' },
      { key: 'redline', label: 'Redline', inspect: '/gallery/#item/example%3Asaltline%2Fredline' },
      { key: 'afterglow', label: 'Afterglow', inspect: '/gallery/#item/example%3Asaltline%2Fafterglow' },
    ],
    modelNote:
      'These are the compact copies that the playable page loads. For the town, pack.py leaves out pieces that are too small or too hidden for the player to see. The gallery opens its own copies, so its counts can differ. A scene that you build yourself is larger.',
    edit: {
      heading: 'Change one letter in the house list',
      parameter: 'WEST_HOUSES',
      location: 'examples/saltline/layout.py (L116\u2013L125)',
      originalLabel: 'Original · the ninth letter is "g"',
      originalDetail:
        'WEST_HOUSES starts "adcbadghg". Each letter picks a row of HOUSES. Kind "g" is 6.6 m wide with two floors.',
      changedLabel: 'Changed · the ninth letter is "i"',
      changedDetail:
        'The list now starts "adcbadghi". Kind "i" is also 6.6 m wide, with three floors and another stone colour. That house changes and nothing else moves. A letter of another width moves the rest of the row. If you change the eighth letter from "h" to "i" instead, the 21 houses below it and two pines move up the street.',
      fixed: [
        'The other 327 placements keep their position, turn and parameters.',
        'The town still uses 64 different assets, which is the most a scene can hold. Reuse a kind that is already in HOUSES. A kind with new parameters would be the 65th.',
        'The street, lamps, cables and traffic follow BENDS and GRADE. They do not read the house list.',
        'Every floor is 2.9 m high (STOREY), whatever the kind of house.',
      ],
      commands: [
        { label: 'Copy the workshop', cmd: 'greenware examples --copy example:saltline --out programs' },
        { label: 'Build one house of kind "i" first', cmd: 'greenware build --program programs/saltline/townhouse.gw.py --params \'{"width":6.6,"floors":3,"shop":false,"tint":4,"roof":"none"}\' --out out' },
        { label: 'Build the whole town (a long build)', cmd: 'greenware build --program programs/saltline/saltline.scene.gw.py --out out/scene' },
        { label: 'Check boats, trees and support in the built town', cmd: 'python programs/saltline/clearance.py out/scene/saltline/saltline.scene.glb' },
        { label: 'Build Redline in cobalt (needs the skin extra)', cmd: 'greenware build --program programs/saltline/redline.gw.py --params \'{"colorway":"cobalt","detail":"web"}\' --out out/redline' },
      ],
    },
    requirements: [
      'The town needs only the base Greenware package (Python 3.11+).',
      'Redline and Afterglow also need the optional skin extra.',
      'WebGPU graphics driver required for preview sheets.',
    ],
    viewerNote:
      'Greenware builds the town and both characters. Movement, cloth, soft tissue, muscle, the sky and the water belong to the playable page.',
    filesOverview: [
      ['saltline.scene.gw.py', 'The town scene. It places everything that layout.py lists.'],
      ['layout.py', 'Where everything stands: the street, the houses, lamps, traffic, people and the harbour.'],
      ['townhouse.gw.py', 'A terraced shop or house, with steps that fit the slope.'],
      ['palette.py', 'The colours that the whole town shares.'],
      ['kit.py', 'Gathers the pieces of a program into one mesh per material.'],
      ['arch.py', 'Rails, blinds, shop fronts and the café bar.'],
      ['flora.py', 'Bark, needles, blooms and agave.'],
      ['redline.gw.py', 'Redline, with a crimson or cobalt outfit.'],
      ['afterglow.gw.py', 'Afterglow, with a pink bomber jacket and harness.'],
      ['figure.py', 'Builds either character from the same skeleton and body code.'],
      ['marks.py', 'Where each joint sits, for both characters.'],
      ['wardrobe.py', 'The outfit and detail choices, and how finishes share one material.'],
      ['redline_clothing.py', 'Mesh data for the clothes of Redline.'],
      ['afterglow_clothing.py', 'Mesh data for the clothes of Afterglow.'],
      ['pack.py', 'Makes the compact copy that the site plays.'],
      ['clearance.py', 'Checks boats, trees and support in the built scene.'],
    ],
    excerpts: [
      {
        title: 'Place the whole town from one layout file',
        file: 'saltline/saltline.scene.gw.py',
        start: 11,
        end: 21,
        firstLine: 'def build(p):',
        lastLine: 'return scene',
        mustContain: ['for program, key, at, turn, params in placements():', 'programs[program] = scene.asset(program+".gw.py")', 'scene.place(programs[program], key=key, at=at, turn=turn, params=params or None)'],
        highlight: [16, 18, 19],
        summary: 'The scene holds no positions. layout.placements() yields a program name, a key, a position, a turn and parameters for each asset.',
        annotations: [
          { range: [17, 18], text: 'Each program is named once, however many times it stands in the town. 32 programs fill 328 placements.' },
          { lines: [19], text: 'The same program with the same parameters is one shared asset. Different parameters make another. The 73 townhouses come from 11 versions.' },
        ],
      },
      {
        title: 'Turn a row of letters into a row of houses',
        file: 'saltline/layout.py',
        start: 115,
        end: 145,
        firstLine: '# (width, floors, shop front, stone, roof) per house kind.',
        lastLine: 'near += width',
        mustContain: [
          'WEST_HOUSES = "adcbadghgfiefffjijjeejeefjgff"',
          '"g": (6.6, 2, False, 2, "none"), "h": (7.8, 2, False, 3, "parapet")',
          '"i": (6.6, 3, False, 4, "none")',
          'x = swing(y)+(WEST_FRONT if side < 0 else EAST_FRONT)',
          'yield side, i, y, x, fall(near)+.133, kind',
        ],
        highlight: [124, 125, 143, 144],
        summary: 'rows() walks down each side of the street. Every house starts where the one above it ends.',
        annotations: [
          { range: [116, 122], text: 'Ten kinds of house. A row gives the width, floors, shop front, stone colour and roof.' },
          { range: [124, 125], text: 'One letter per house from the top of the street down, for 29 houses on the west side and 33 on the east.' },
          { lines: [143], text: 'swing() is how far the street axis bends east or west at that distance. The house fronts follow the bend.' },
          { lines: [144], text: 'fall() is the height of the pavement. Each house takes it at its uphill edge, so the terrace steps down the hill.' },
        ],
      },
      {
        title: 'Fit the doorstep to the slope',
        file: 'saltline/townhouse.gw.py',
        start: 34,
        end: 48,
        firstLine: '# Plinth, notched for the steps: solid to each side of the door and behind the flight.',
        lastLine: 'b.span(pick(rng, P.ASHLAR), (door-LANDING/2, y, -2.), (door+LANDING/2, y+tread, top_i), "stone")',
        mustContain: ['risers = int(np.ceil((.13+GRADE*(w/2+abs(door)))/RISE))', 'tread = FLIGHT/risers', 'for i in range(risers if p.stoop else 0):'],
        highlight: [43, 44],
        summary: 'The ground floor is level but the pavement falls away. The house counts the steps that it needs from its own width and the grade of the street.',
        annotations: [
          { range: [37, 41], text: 'A notch in the stone plinth leaves room for the steps. With stoop off there is no notch, for the houses on level ground.' },
          { lines: [43], text: 'GRADE comes from layout.py. A 5.3 m shop gets four steps and a 6.6 m house gets five.' },
          { lines: [44], text: 'The flight is always 1.2 m deep. More steps make each tread shallower.' },
        ],
      },
      {
        title: 'Build two characters on one skeleton',
        file: 'saltline/figure.py',
        start: 42,
        end: 61,
        firstLine: 'def skeleton(a, M, top):',
        lastLine: 'return bones',
        mustContain: ['The 21 joints, each bone running from its landmark to the next.', "chain(['hips', 'spine', 'chest', 'neck', 'head'], None", "for side in ['left_', 'right_']:"],
        highlight: [53, 57, 59, 60],
        summary: 'redline.gw.py and afterglow.gw.py both call figure(). M holds the joint positions of one of them, from marks.py.',
        annotations: [
          { range: [46, 55], text: 'chain() runs each bone from its own landmark to the next one, so moving a landmark moves both bones that meet there.' },
          { range: [57, 60], text: 'Five joints make the trunk and head. Each arm and each leg adds four more. Both characters get the same 21 names.' },
        ],
      },
    ],
  },
  {
    slug: 'dove',
    exampleId: 'example:dove',
    workshop: 'dove',
    title: 'Dove Wash',
    headline: 'Let the rain in. <em>Keep the plants rooted.</em>',
    overline: 'Scene · Desert wash and road',
    summary:
      'One height function shapes a desert wash with a road, a culvert, Joshua trees and scrub. Set runoff to 1 and the stream bed is cut deeper, water fills it and two shrubs move to higher gravel.',
    seoDescription:
      'Annotated Python walkthrough for Dove Wash: shape desert terrain with one function, set runoff for the first rain and seat plants on the ground.',
    still: 'dove-1600',
    stillWidth: 1600,
    stillHeight: 900,
    srcset: ['dove-800', 'dove-1600'],
    stillAlt: 'A concrete culvert beside a red dirt bank with Joshua trees',
    stillCaption: 'Dove Wash. The ground, culvert, rocks and plants are all Python.',
    liveLinks: [
      { label: 'Ride through Dove Wash', href: '/dove/', primary: true, requiresWorkshops: true },
      { label: 'Inspect the wash in 3D', href: '/gallery/#item/example%3Adove', requiresWorkshops: true },
    ],
    modelKeys: [
      { key: 'wash', label: 'Dove Wash · runoff = 0', inspect: '/gallery/#item/example%3Adove', requiresWorkshops: true },
      { key: 'runoff', label: 'Dove Wash · runoff = 1' },
    ],
    modelNote:
      'These are the copies that the ride loads, with reduced rock and gravel. The motorcycle and the steel bridge are separate files. The gallery opens its own copies, so its counts can differ. A scene that you build yourself is larger.',
    edit: {
      heading: 'Set runoff to 1 for the first rain',
      parameter: 'runoff',
      location: 'examples/dove/dove.scene.gw.py (L5, L15\u2013L18)',
      originalLabel: 'Original · runoff = 0',
      originalDetail:
        'The wash is dry. Two of the eight shrubs grow in the stream bed, and the ground has no water surface.',
      changedLabel: 'Changed · runoff = 1',
      changedDetail:
        'The stream bed is up to 0.36 m lower. A water surface lies at 0.1 m, the banks darken where they are wet, and the two shrubs move to gravel beside the stream. The build stops if a tree or shrub would stand in the water.',
      fixed: [
        'The three Joshua trees and the other six shrubs keep their position and turn.',
        'The road and the culvert do not change.',
        'Every rock and stone keeps its plan position. Stones in the stream bed move down with it.',
        'The block of ground stays 40 m by 32 m, with a height every 0.125 m.',
      ],
      commands: [
        { label: 'Copy the workshop', cmd: 'greenware examples --copy example:dove --out programs' },
        { label: 'Build one Joshua tree first', cmd: 'greenware build --program programs/dove/joshua.gw.py --out out' },
        { label: 'Build the dry wash (a longer build)', cmd: 'greenware build --program programs/dove/dove.scene.gw.py --out out' },
        { label: 'Build the wash after rain', cmd: 'greenware build --program programs/dove/dove.scene.gw.py --params \'{"runoff":1}\' --out out/runoff' },
        { label: 'Build the motorcycle in blue', cmd: 'greenware build --program programs/dove/kestrel.gw.py --params \'{"paint":"#27478A"}\' --out out/blue' },
      ],
    },
    requirements: [
      'Base Greenware package (Python 3.11+). No optional extras or image files are needed.',
      'The surface maps for the ground, road, concrete and bark are drawn in Python.',
      'WebGPU graphics driver required for preview sheets.',
    ],
    viewerNote:
      'The scene holds the ground, road, culvert and plants. The Kestrel motorcycle and the steel bridge build on their own, and the ride adds them. The rider, sky, distant ridges and controls belong to the site.',
    filesOverview: [
      ['dove.scene.gw.py', 'The scene, its light and the placement of every tree and shrub.'],
      ['wash_land.py', 'The shape of the ground and where things grow.'],
      ['bajada.gw.py', 'The ground asset, with its rocks, road, small plants and water.'],
      ['wash_rock.py', 'Rock outcrops, scree and gravel.'],
      ['wash_plants.py', 'Small ground plants.'],
      ['wash_paving.py', 'The road on each side of the culvert.'],
      ['wash_surfaces.py', 'The painted surface maps for the ground, stone, road and water.'],
      ['culvert.gw.py', 'The concrete culvert that carries the road.'],
      ['trestle.gw.py', 'The steel truss bridge. It builds on its own.'],
      ['kestrel.gw.py', 'The Kestrel 450 motorcycle, with rolling wheels. It builds on its own.'],
      ['joshua.gw.py', 'The Joshua tree, with simpler distant versions.'],
      ['scrub.gw.py', 'The flowering shrub, with simpler distant versions.'],
    ],
    excerpts: [
      {
        title: 'Pass one parameter to the ground and the planting',
        file: 'dove/dove.scene.gw.py',
        start: 5,
        end: 21,
        firstLine: 'PARAMS={"runoff":0}',
        lastLine: 'return scene',
        mustContain: ['scene.place(bank,key="fans",params={"runoff":p.runoff})', 'ground=surface(p.runoff)', 'for kind,key,xyz,angle,low,high in planting(ground,p.runoff):', 'assert .0<low<=high<.28, (key,low,high)'],
        highlight: [5, 15, 17, 18],
        summary: 'The scene gives runoff to the ground asset, then samples the same surface to stand the plants on it.',
        annotations: [
          { lines: [14, 20], text: 'One Joshua tree and one shrub are built. The scene places the tree three times and the shrub eight times, each with its own turn.' },
          { range: [17, 18], text: 'surface() is the function that the ground asset also calls, so plants and ground agree in both versions.' },
          { lines: [19], text: 'The build stops if the ground under the foot of a plant rises 28 cm or more above its origin. That slope is too steep.' },
        ],
      },
      {
        title: 'Shape the ground, then choose where plants grow',
        file: 'dove/wash_land.py',
        start: 84,
        end: 101,
        firstLine: 'def surface(wet):',
        lastLine: 'return trees,shrubs',
        mustContain: ['g=terrain.Ground(height(x,y,wet),cell=SPACING,origin=(-E,-N))', 'g=g.pool((-3.8,-N,3.8,N),level=SEA)', 'offsets=[(-3.21,-9.8),(2.98,11.25)] if wet else [', 'trees=[(-7.70,-8.41,36), (8.31,7.925,129), (-13.9,10.795,-28)]'],
        highlight: [87, 88, 89, 95],
        summary: 'height() returns the ground level for any x and y. surface() samples it on a grid and adds the water when it is wet.',
        annotations: [
          { range: [86, 87], text: 'The grid covers 40 m by 32 m with a sample every 0.125 m. Edit height() in the same file to reshape the wash.' },
          { range: [88, 89], text: 'pool() adds water at the level SEA. bajada.gw.py draws it with water_mesh(), which covers only the ground below that level.' },
          { range: [95, 96], text: 'The first two shrubs have a dry place in the stream bed and a wet place beside it.' },
          { range: [97, 100], text: 'Each tree and shrub is an x, a y and a turn in degrees. Add a row to plant another.' },
        ],
      },
      {
        title: 'Seat every plant on the slope',
        file: 'dove/wash_land.py',
        start: 109,
        end: 121,
        firstLine: 'def planting(g,wet):',
        lastLine: 'yield kind,key,(x,y,z),angle,min(heights)-z,max(heights)-z',
        mustContain: ['samples=g.points(foot)', 'assert min(heights)>SEA, key', 'z=min(heights)-.014'],
        highlight: [116, 119, 120],
        summary: 'No plant has a height in the list. planting() measures the ground under the foot of each one and sets it there.',
        annotations: [
          { range: [113, 116], text: 'The ground is sampled at the centre and around two rings, 97 points in all.' },
          { range: [118, 119], text: 'In the wet version, a plant whose foot reaches the water stops the build and names itself.' },
          { lines: [120], text: 'The origin goes 14 mm below the lowest point, so no root floats on the downhill side.' },
        ],
      },
      {
        title: 'Give the Joshua tree simpler distant versions',
        file: 'dove/joshua.gw.py',
        start: 234,
        end: 251,
        firstLine: 'def build(p):',
        lastLine: 'return a',
        mustContain: ["rules[name+'_rind']=drop(2)", "rules[name+'_distant']=show_from(2)", 'a.levels(count=3,spines=drop(1),needles=show_from(1),thatch=drop(2),**rules)', 'a.targets(cover_by_band={1:.10,2:.16})'],
        highlight: [243, 244, 249, 250],
        summary: 'The program models the near leaves and bark, and the simpler ones that replace them at a distance. The tree has three levels.',
        annotations: [
          { range: [240, 245], text: 'AXES holds the trunk and ten limbs. Each gets full bark, plainer bark for the last level and a head of leaves.' },
          { lines: [249], text: 'drop(1) removes the detailed leaves at the first far level. show_from(1) brings in the plain ones at the same step.' },
          { lines: [250], text: 'Each far level has a target for how far its cover may differ from the near tree. The first allows 10% and the second allows 16%.' },
        ],
      },
    ],
  },
])

/** Which files a page prints. Past the limit the longest give way first. A quoted file always stays. */
export function printedFiles(files, quoted, most = MOST_SOURCE) {
  const printed = new Set(files.map(f => f.file))
  let total = files.reduce((sum, f) => sum + f.length, 0)
  for (const { file, length } of [...files].sort((a, b) => b.length - a.length || a.file.localeCompare(b.file))) {
    if (total <= most) break
    if (quoted.has(file)) continue
    printed.delete(file)
    total -= length
  }
  return printed
}

export function loadWalkthroughs({ examplesRoot = EXAMPLES_ROOT, siteRoot = SITE_ROOT, figure = true, workshops = withDove() } = {}) {
  const index = readExampleIndex(examplesRoot)
  const models = readModelData(siteRoot)
  const byId = new Map(index.examples.map(e => [e.id, e]))

  return WALKTHROUGH_SPECS.map(spec => {
    const entry = byId.get(spec.exampleId)
    if (!entry) throw Error(`Missing example index entry for ${spec.exampleId}`)
    const workshopFiles = index.workshops[spec.workshop]
    if (!Array.isArray(workshopFiles) || !workshopFiles.length) {
      throw Error(`Missing workshop files for ${spec.workshop}`)
    }
    const excerpts = spec.excerpts.map(ex => extractExcerpt(ex, { examplesRoot, index }))
    const live = l => (figure || !l.requiresFigure) && (workshops || !l.requiresWorkshops)
    const resolvedModels = spec.modelKeys.map(m => ({ ...m, inspect: m.inspect && live(m) ? m.inspect : null, data: models[m.key] }))
    const liveLinks = spec.liveLinks.filter(live)
    const quoted = new Set(spec.excerpts.map(ex => ex.file.split('/').pop()))
    const entryFile = spec.excerpts[0].file.split('/').pop()
    const programs = workshopFiles.filter(f => f.endsWith('.py')).map(file => {
      const full = resolveAllowedExample(spec.workshop + '/' + file, examplesRoot, index)
      const named = spec.filesOverview.find(([f]) => f === file)?.[1]
      // Mesh data runs to megabytes. It is never printed, so it is not read either.
      const bytes = statSync(full).size
      if (bytes > 2 * MOST_SOURCE) return { file, role: named || 'Mesh data', length: bytes }
      const text = readFileSync(full, 'utf8').replace(/\r\n/g, '\n')
      return { file, role: named || text.match(/"""([^"\n]+)/)?.[1] || 'Python module', text, length: text.length }
    })
    const printed = printedFiles(programs, quoted)
    return {
      ...spec,
      url: `${ORIGIN}/code/${spec.slug}/`,
      path: `/code/${spec.slug}/`,
      markdownPath: `/code/${spec.slug}.md`,
      markdownUrl: `${ORIGIN}/code/${spec.slug}.md`,
      githubDir: `${REPO_TREE}examples/${spec.workshop}`,
      entry,
      workshopFiles,
      sources: programs.filter(f => printed.has(f.file))
        .map(({ file, role, text }) => ({ file, role, text, id: 'part-' + file.replaceAll('.', '-') }))
        .sort((a, b) => Number(b.file === entryFile) - Number(a.file === entryFile)),
      linked: programs.filter(f => !printed.has(f.file))
        .map(({ file, role, length }) => ({ file, role, length, url: `${REPO_BLOB}examples/${spec.workshop}/${file}` })),
      copyCommand: copyCommand(entry),
      excerpts,
      models: resolvedModels,
      liveLinks,
    }
  })
}

function robotsMeta(indexable, forceNoindex = false) {
  return `<meta name="robots" content="${indexable && !forceNoindex ? 'index, follow' : 'noindex, nofollow'}" />`
}

function jsonLdScript(data) {
  const safeJson = JSON.stringify(data, null, 2).replaceAll('<', '\\u003c')
  return `<script type="application/ld+json">\n${safeJson}\n</script>`
}

function renderMasthead(active) {
  const current = key => (active === key ? ' aria-current="page"' : '')
  return `<header class="wrap masthead">
      <a class="brand" href="/" aria-label="Greenware home"><img src="/identity/sprout.webp" width="42" height="42" alt="">Greenware</a>
      <nav aria-label="Main navigation">
        <a href="/gallery/"${current('gallery')}>Gallery</a>
        <a href="/examples/"${current('examples')}>Examples</a>
        <a href="/code/"${current('code')}>Code</a>
        <a href="/docs/"${current('docs')}>Docs</a>
        <a href="/#engines">Engines</a>
        <a class="repo-link" href="${REPO_URL}" target="_blank" rel="noopener noreferrer">GitHub ${svgIcon('up')}</a>
      </nav>
      <a class="button line-button header-cta" href="${active === 'docs' ? '/code/' : '/docs/'}">${active === 'docs' ? 'Browse code' : 'Get started'} ${svgIcon('up')}</a>
    </header>`
}

function renderFooter() {
  return `<footer class="wrap ruled">
      <a class="brand" href="/"><img src="/identity/sprout.webp" width="34" height="34" alt="">Greenware</a>
      <span>Made by Instrukt Labs</span>
      <a href="/code/">Code</a>
      <a href="${CONTRIBUTE_URL}" target="_blank" rel="noopener noreferrer">Contribute</a>
      <a href="https://instruktlabs.com/discord/greenware" target="_blank" rel="noopener noreferrer" aria-label="Join Greenware on Discord">Discord</a>
      <a href="/llms.txt">llms.txt</a>
      <a href="/identity/notices.txt">Credits</a>
      <a href="#content">Back to top ↑</a>
    </footer>`
}

const shareMeta = [
  '<meta property="og:image" content="https://greenware.dev/stills/greenware-social.jpg" />',
  '<meta property="og:image:alt" content="Greenware. Build 3D game assets in Python." />',
  '<meta name="twitter:image" content="https://greenware.dev/stills/greenware-social.jpg" />',
  '<meta name="twitter:image:alt" content="Greenware. Build 3D game assets in Python." />',
  '<meta property="og:image:type" content="image/jpeg" />',
  '<meta property="og:image:width" content="1200" />',
  '<meta property="og:image:height" content="630" />',
].join('\n    ')

function renderShell({
  title,
  description,
  canonical,
  ogType = 'website',
  indexable,
  forceNoindex = false,
  jsonLd,
  alternateMd,
  cssFiles,
  jsFile,
  activeNav = 'code',
  bodyClass = 'code-doc',
  mainHtml,
}) {
  const cssLinks = cssFiles.map(href => `    <link rel="stylesheet" href="${href}" />`).join('\n')
  const jsTag = jsFile ? `\n    <script type="module" src="${jsFile}"></script>` : ''
  const canonicalTag = canonical ? `\n    <link rel="canonical" href="${canonical}" />` : ''
  const ogBlock = canonical ? `
    <meta property="og:type" content="${ogType}" />
    <meta property="og:site_name" content="Greenware" />
    <meta property="og:title" content="${escapeHtml(title)}" />
    <meta property="og:description" content="${escapeHtml(description)}" />
    <meta property="og:url" content="${canonical}" />
    ${shareMeta}
    <meta name="twitter:card" content="summary_large_image" />
    <meta name="twitter:title" content="${escapeHtml(title)}" />
    <meta name="twitter:description" content="${escapeHtml(description)}" />` : ''
  const altMdTag = alternateMd
    ? `\n    <link rel="alternate" type="text/markdown" href="${alternateMd}" title="Plain Markdown version" />`
    : ''
  const ldBlock = jsonLd ? `\n    ${jsonLdScript(jsonLd)}` : ''

  return `<!doctype html>
<html lang="en">
  <head>
    <meta charset="UTF-8" />
    <meta name="viewport" content="width=device-width, initial-scale=1, viewport-fit=cover" />
    <meta name="theme-color" content="#f8f7f2" />
    <title>${escapeHtml(title)}</title>
    <meta name="description" content="${escapeHtml(description)}" />
    ${robotsMeta(indexable, forceNoindex)}${canonicalTag}${ogBlock}
    <link rel="icon" type="image/svg+xml" href="/identity/sprout.svg" />${altMdTag}
    <link rel="alternate" type="application/json" href="/examples-index.v1.json" title="Greenware examples index" />
${cssLinks}${ldBlock}
  </head>
  <body class="${bodyClass}">
    <a href="#content" class="skip">Skip to content</a>
    ${renderMasthead(activeNav)}
    <main id="content" class="wrap">
${mainHtml}
    </main>
    ${renderFooter()}
    <div role="status" id="notice"></div>${jsTag}
  </body>
</html>
`
}

function renderCopyButton(text, label = 'Copy', kind = 'Command') {
  // Hidden until progressive enhancement activates clipboard support; selectable natively without JS.
  return `<button type="button" class="copy-btn" hidden data-copy-text="${escapeHtml(text)}" data-copy-kind="${escapeHtml(kind)}" aria-label="${escapeHtml(label)}">${svgIcon('copy')}<span>Copy</span></button>`
}

function renderCommandBlock(label, cmd) {
  return `<div class="cmd-row">
    <div class="cmd-head">
      <span class="cmd-label">${escapeHtml(label)}</span>
      ${renderCopyButton(cmd, `Copy command: ${label}`, 'Command')}
    </div>
    <div class="code-scroll cmd-scroll" tabindex="0" role="region" aria-label="${escapeHtml(label)}">
      <pre><code>${escapeHtml(cmd)}</code></pre>
    </div>
  </div>`
}

function installCommand(released) {
  return released ? 'python -m pip install greenware' : `python -m pip install ./wheels/greenware-${version}-py3-none-any.whl`
}

function renderOsSetupGrid(released) {
  const blocks = [
    {
      os: 'Windows · PowerShell 7',
      cmd: `py -3.13 -m venv .venv\n. ./.venv/Scripts/Activate.ps1\n${installCommand(released)}\ngreenware discover --capabilities`,
    },
    {
      os: 'macOS · zsh',
      cmd: `python3.13 -m venv .venv\nsource .venv/bin/activate\n${installCommand(released)}\ngreenware discover --capabilities`,
    },
    {
      os: 'Linux · bash',
      cmd: `python3.13 -m venv .venv\nsource .venv/bin/activate\n${installCommand(released)}\ngreenware discover --capabilities`,
    },
  ]
  return `<div class="os-grid">
    ${blocks.map(b => `<div class="os-card">
      <div class="cmd-head"><span class="mono">${escapeHtml(b.os)}</span>${renderCopyButton(b.cmd, `Copy ${b.os} setup commands`, 'Command')}</div>
      <div class="code-scroll" tabindex="0" role="region" aria-label="${escapeHtml(b.os)} setup commands"><pre><code>${escapeHtml(b.cmd)}</code></pre></div>
    </div>`).join('\n    ')}
  </div>`
}

function renderPlatformTable() {
  return `<div class="table-scroll" tabindex="0" role="region" aria-label="Game editor platform support">
    <table class="data-table">
      <thead>
        <tr>
          <th scope="col">Target</th>
          <th scope="col">Windows</th>
          <th scope="col">macOS</th>
          <th scope="col">Linux</th>
          <th scope="col">Greenware import verified on</th>
        </tr>
      </thead>
      <tbody>
        ${PLATFORM_MATRIX.map(row => `<tr>
          <th scope="row">${escapeHtml(row.target)}</th>
          <td>${escapeHtml(row.windows)}</td>
          <td>${escapeHtml(row.macos)}</td>
          <td>${escapeHtml(row.linux)}</td>
          <td>${escapeHtml(row.verifiedOn.join(', '))}</td>
        </tr>`).join('\n        ')}
      </tbody>
    </table>
  </div>`
}

function guide({ released, indexable, cssFiles, jsFile }) {
  const title = 'Greenware documentation'
  const canonical = ORIGIN + '/docs/'
  const description = 'Build and revise your first model with Python, the Greenware CLI or an MCP agent. Inspect the geometry and compare revisions before delivery.'
  const sections = [
    ['build', 'Build a bench', 'In a new project folder, copy the whole workshop so its helper modules travel with the bench. Build the default version first. Keep out/bench as your baseline.',
      'greenware examples --copy example:trailstop/bench --out programs\ngreenware build --program programs/trailstop/bench.gw.py --out out\ngreenware measure --bundle out/bench --contacts'],
    ['inspect', 'Check the shape', 'Read the dimensions and contact report. Inspect the legs and seat in clay, then reuse those cameras to judge the finish. Find both sets of views in out/bench/pictures.',
      'greenware picture --bundle out/bench --clay\ngreenware picture --bundle out/bench --cameras out/bench/pictures/clay.cameras.json --no-follow --name finish'],
    ['revise', 'Compare a revision', 'Widen the bench to 1.8 metres. Write to a second folder so you can compare it with the first build. Check which dimensions and attachment points changed before updating your game.',
      `greenware build --program programs/trailstop/bench.gw.py --params '{"width":1.8}' --out studies\ngreenware check --bundle studies/bench --against out/bench`],
    ['python', 'Use the Python SDK', 'Run this script from the same project folder to try another width. The build result gives you a bundle path to pass directly to measurement and comparison.',
      'import greenware as gw\n\nstudy = gw.build(program="programs/trailstop/bench.gw.py", params={"width": 1.6}, out="wide")\nreport = gw.measure(bundle=study.bundle)\nprint(report.levels[0]["bounds_m"], report.attachments)\nprint(gw.check(bundle=study.bundle, against="out/bench").ok)'],
    ['agents', 'Connect an agent', 'Use init to prepare a new Codex workspace. For a client that launches its own MCP server, use the second command as its stdio launch command from the parent folder. Give the agent a measurable change, a baseline to preserve and the views you want back.',
      'greenware init --path workshop --harness codex\ngreenware mcp --workspace workshop'],
    ['deliver', 'Check the destination', 'Greenware renders previews itself. External readers are optional. With your chosen reader configured, check the revised bundle there before replacing the game asset. Keep the program and helpers for the next edit.',
      'greenware matrix --bundle studies/bench --engines three'],
  ]
  const setup = released ? 'Use Python 3.13 in a fresh virtual environment.' : 'Use Python 3.13 and the supplied preview wheel. The public package name is reserved.'
  const links = [['install','Install'], ...sections]
  const mainHtml = `<header class="guide-head"><div class="overline">Documentation</div>
    <h1>From Python to a <em>game asset.</em></h1><p class="lead">${description}</p></header>
    <nav class="guide-nav" aria-label="On this page">${links.map(([id,name],i)=>`<a href="#${id}">0${i+1} &nbsp; ${name}</a>`).join('')}<a href="/docs.md">Markdown ↗</a></nav>
    <section class="code-section ruled" id="install"><div class="section-intro"><h2>Install</h2><p>${setup}</p></div>${renderOsSetupGrid(released)}</section>
    ${sections.map(([id,name,body,cmd])=>`<section class="guide-step ruled" id="${id}"><div><h2>${name}</h2><p>${body}</p>
    ${id === 'agents' ? '<a class="inline-link" href="/llms.txt">Agent guide</a> · <a class="inline-link" href="/examples-index.v1.json">Examples JSON</a>' : ''}
    ${id === 'deliver' ? '<a class="inline-link" href="/#engines">Engine helpers</a>' : ''}
    ${id === 'revise' ? '<a class="inline-link" href="/#how">Try a live edit</a>' : ''}</div>
    ${renderCommandBlock(id === 'python' ? 'Python' : 'Terminal',cmd)}</section>`).join('')}`
  const markdown = ['# ' + title,description, '## Install',setup,installCommand(released),
    ...sections.flatMap(([id,name,body,cmd]) => ['## ' + name,body,'~~~' + (id === 'python' ? 'python' : 'sh') + '\n' + cmd + '\n~~~']),
    '[Agent guide](/llms.txt) · [Source library](/code/) · [Engine helpers](/#engines)'].join('\n\n')
  return { markdown, html: renderShell({title,description,canonical,
    indexable,cssFiles,jsFile,mainHtml,activeNav:'docs',
    alternateMd:'/docs.md',jsonLd:{'@context':'https://schema.org','@type':'TechArticle',name:title,url:canonical,description}}) }
}

function renderCodeIndexHtml({ released, walkthroughs, index, indexable, figure, cssFiles, jsFile }) {
  const techniques = index.examples.filter(e => e.tags.includes('technique') && packaged(e))
  const jsonLd = {
    '@context': 'https://schema.org',
    '@graph': [
      {
        '@type': 'BreadcrumbList',
        itemListElement: [
          { '@type': 'ListItem', position: 1, name: 'Greenware', item: `${ORIGIN}/` },
          { '@type': 'ListItem', position: 2, name: 'Code walkthroughs', item: `${ORIGIN}/code/` },
        ],
      },
      {
        '@type': 'CollectionPage',
        name: 'Greenware · Code walkthroughs',
        url: `${ORIGIN}/code/`,
        description:
          'Annotated Python source walkthroughs for Aurelian, Meridian Anchorage, Gallery of Tides, The Pump Vault environment, Saltline and Dove Wash.',
        publisher: { '@type': 'Organization', name: 'Instrukt Labs', url: `${ORIGIN}/` },
        mainEntity: {
          '@type': 'ItemList',
          itemListElement: walkthroughs.map((w, i) => ({
            '@type': 'ListItem',
            position: i + 1,
            item: {
              '@type': 'SoftwareSourceCode',
              name: w.title,
              description: w.summary,
              url: w.url,
              programmingLanguage: 'Python',
              runtimePlatform: ['Windows', 'macOS', 'Linux'],
              license: LICENSE_CODE_URL,
            },
          })),
        },
      },
    ],
  }

  const cards = walkthroughs.map(w => {
    const primaryModel = w.models[0].data
    const fileCount = w.workshopFiles.length
    const readLabel = w.title.startsWith('The ')
      ? `Read ${w.title} Python walkthrough`
      : `Read the ${w.title} Python walkthrough`
    const vaultFanArtNote = w.slug === 'pumpvault' && figure
      ? `<p class="card-fanart">Environment code and GLB only. The live 3D scene includes Bane as third-party fan art (not affiliated or endorsed; excluded from CC0-1.0 and Apache-2.0). His program is a separate example.</p>`
      : ''
    return `<article class="walk-card">
      <a class="walk-thumb" href="${w.path}" aria-label="${escapeHtml(readLabel)}">
        <img src="/stills/${w.still}.webp" width="${w.stillWidth}" height="${w.stillHeight}" alt="${escapeHtml(w.stillAlt)}" loading="lazy" />
        <span class="chip">${escapeHtml(w.workshop)}</span>
      </a>
      <div class="walk-body">
        <div class="badge-row">
          <span class="pill pill-code">Apache-2.0 code</span>
          <span class="pill pill-art">CC0-1.0 art</span>
          ${w.slug === 'pumpvault' && figure ? '<span class="pill pill-fanart">Scene has Bane fan art</span>' : ''}
          <span class="mono soft-meta">${fileCount} files · ${formatNumber(primaryModel.triangles)} tris</span>
        </div>
        <h3><a href="${w.path}">${escapeHtml(w.title)} ${svgIcon('arrow')}</a></h3>
        <p>${escapeHtml(w.summary)}</p>
        ${vaultFanArtNote}
        <p class="edit-note"><strong>One edit:</strong> ${escapeHtml(w.edit.heading)} in <code>${escapeHtml(w.edit.location)}</code>.</p>
        ${w.copyCommand ? `<div class="walk-cli">
          <div class="walk-cli-scroll" tabindex="0" role="region" aria-label="Copy command for ${escapeHtml(w.title)}"><code>${escapeHtml(w.copyCommand)}</code></div>
          ${renderCopyButton(w.copyCommand, `Copy command for ${w.title}`, 'Command')}
        </div>` : `<p class="fine">${escapeHtml(WAITING_NOTE)}</p>`}
        <div class="actions walk-actions">
          <a class="button primary" href="${w.path}">Read walkthrough ${svgIcon('arrow')}</a>
          <a class="text-link" href="${w.path}#parts">Full source</a>
          ${w.liveLinks[0] ? `<a class="text-link" href="${w.liveLinks[0].href}">${escapeHtml(w.liveLinks[0].label)} ${svgIcon('up')}</a>` : ''}
          <a class="text-link" href="${w.markdownPath}">Markdown</a>
        </div>
      </div>
    </article>`
  }).join('\n')

  const techniqueRows = techniques.map(t => {
    const cmd = `greenware examples --copy ${t.id} --out programs`
    const req = t.requires?.length ? ` · requires ${t.requires.join(', ')}` : ''
    return `<tr>
      <th scope="row"><strong>${escapeHtml(t.title)}</strong><div class="fine">${escapeHtml(t.description)}</div></th>
      <td>${escapeHtml(t.edit)}${req ? `<div class="fine">${escapeHtml(req.slice(3))}</div>` : ''}</td>
      <td><code class="inline-cmd">${escapeHtml(cmd)}</code></td>
    </tr>`
  }).join('\n')

  const mainHtml = `
      <nav class="crumbs" aria-label="Breadcrumb">
        <a href="/">Gallery</a><span aria-hidden="true">/</span><span aria-current="page">Code</span>
      </nav>
      <section class="code-hero">
        <div class="code-hero-copy">
          <div class="overline">Annotated Python source</div>
          <h1>Models you can<br><em>read and revise.</em></h1>
          <p class="lead">Every original showcase scene in Greenware is built by real Python modules checked into version control. Read the exact excerpts behind the ship, dock, observatory, pumping station, seaside town and desert wash. There is no browser execution and there are no hidden node graphs.</p>
          <div class="actions">
            <a class="button primary" href="/code/aurelian/">Start with Aurelian ${svgIcon('arrow')}</a>
            <a class="text-link" href="/llms.txt">Plain-text /llms.txt ${svgIcon('up')}</a>
            <a class="text-link" href="/examples-index.v1.json">JSON index (${index.examples.length} examples) ${svgIcon('up')}</a>
          </div>
        </div>
        <aside class="status-box" aria-label="Availability and licensing">
          <div class="mono">${released ? 'Open source' : 'Private preview'} · Instrukt Labs</div>
          <p>${released ? `Install Greenware ${version} from PyPI or work from the source on GitHub. Build and preview assets without a game engine.` : 'Greenware is in private preview. The public package name is reserved and repository links require private access until public release. Run the walkthrough commands with a supplied wheel or trusted checkout.'}</p>
          <ul>
            <li><strong>Core &amp; Python examples:</strong> Apache-2.0</li>
            <li><strong>Optional Blender add-on:</strong> GPL-3.0-or-later</li>
            <li><strong>Five original showcase GLBs, Dove Wash, the Saltline town and characters, and the other example models except the cast emblem:</strong> CC0-1.0</li>
            ${figure ? `<li><strong>Pump Vault character (Bane):</strong> ${escapeHtml(BANE_NOTICE)}</li>` : ''}
          </ul>
        </aside>
      </section>

      <section class="ruled code-section" aria-labelledby="walkthroughs-title">
        <div class="section-intro">
          <div class="overline">${spelled(walkthroughs.length, true)} showcase programs</div>
          <h2 id="walkthroughs-title">Pick a scene to <em>inspect the code.</em></h2>
          <p>Every snippet below is extracted at build time from the real example files with line-range drift verification. Each page pairs the finished frame with one concrete edit, what stays fixed and the commands to rebuild and check it locally.</p>
        </div>
        <div class="walk-grid">
          ${cards}
        </div>
      </section>

      <section class="ruled code-section" id="setup-local" aria-labelledby="setup-local-title">
        <div class="section-intro">
          <div class="overline">Windows · macOS · Linux</div>
          <h2 id="setup-local-title">Run any example <em>on your system.</em></h2>
          <p>Use standard CPython 3.11 or later, a fresh virtual environment and ${released ? 'Greenware from PyPI' : 'your supplied preview wheel (the public package name is reserved)'}. On macOS, pip selects the portable wheel.</p>
        </div>
        ${renderOsSetupGrid(released)}
        <h3 class="subhead">Game editor availability by operating system</h3>
        <p class="fine">Greenware itself runs on Windows, macOS and Linux. Individual game editors keep their own platform requirements; do not assume every editor runs on every OS.</p>
        ${renderPlatformTable()}
      </section>

      <section class="ruled code-section" id="techniques" aria-labelledby="techniques-title">
        <div class="section-intro">
          <div class="overline">Smaller focused studies</div>
          <h2 id="techniques-title">Technique programs <em>to learn one skill.</em></h2>
          <p>Start with a focused technique study when you want to see one capability — like a bench with far levels, a rigged character (<code>example:surveyor</code>) or exact solid fillets — in a single small file. All ${index.examples.length} examples are also indexed in <a class="inline-link" href="/examples-index.v1.json">/examples-index.v1.json</a>.</p>
        </div>
        <div class="table-scroll" tabindex="0" role="region" aria-label="Technique examples">
          <table class="data-table">
            <thead>
              <tr>
                <th scope="col">Technique</th>
                <th scope="col">Suggested edit</th>
                <th scope="col">Copy command</th>
              </tr>
            </thead>
            <tbody>
              ${techniqueRows}
            </tbody>
          </table>
        </div>
      </section>

      <section class="ruled contribute-band" aria-labelledby="contribute-title">
        <div>
          <div class="overline">Contributions welcome</div>
          <h2 id="contribute-title">Tighten an example or <em>fix an importer.</em></h2>
          <p>Share a small Python program that reproduces a geometry or importer bug, refine a technique study or clarify a platform guide. Windows, macOS and Linux contributors are equally welcome. Code contributions follow Apache-2.0 and original showcase art follows CC0-1.0.</p>
        </div>
        <div class="actions">
          <a class="button primary" href="${CONTRIBUTE_URL}" target="_blank" rel="noopener noreferrer">Read CONTRIBUTING.md ${svgIcon('up')}</a>
          <a class="text-link" href="/code.md">Read this index as Markdown</a>
        </div>
      </section>`

  return renderShell({
    title: 'Greenware · Code walkthroughs in Python',
    description:
      'Read Python programs for a starship, orbital dock, gallery, pump vault, seaside town and desert wash. Change a parameter and rebuild the model locally.',
    canonical: `${ORIGIN}/code/`,
    indexable,
    jsonLd,
    alternateMd: '/code.md',
    cssFiles,
    jsFile,
    activeNav: 'code',
    mainHtml,
  })
}

function sourceSize(length) {
  return length < 1e6 ? Math.round(length / 1000) + ' KB' : (length / 1e6).toFixed(1) + ' MB'
}

function renderParts(w) {
  return `<section class="ruled code-section" id="parts" aria-labelledby="parts-title">
    <div class="section-intro">
      <div class="overline">${escapeHtml(w.title)} · ${w.sources.length + w.linked.length} Python files</div>
      <h2 id="parts-title">Explore the <em>source.</em></h2>
      <p>Open a file to read or copy it in full. Search by part, function or material.${w.slug === 'pumpvault' ? ' This program builds the environment only.' : ''}${w.linked.length ? ` ${w.sources.length} files are printed here. The other ${spelled(w.linked.length)} are listed below them and open on GitHub.` : ''}</p>
    </div>
    <label class="part-filter" hidden>Find a part <input type="search" placeholder="Search all files" autocomplete="off"><output aria-live="polite"></output></label>
    ${w.sources.map(({file,role,text,id}) => `<details class="part" id="${id}">
      <summary><strong>${escapeHtml(file)}</strong><span>${escapeHtml(role)}</span></summary>
      <div class="cmd-head"><a class="inline-link" href="#${id}">Link to file</a>
      <button type="button" class="copy-btn" hidden data-copy-file>Copy file</button></div>
      <div class="code-scroll" tabindex="0" role="region" aria-label="${escapeHtml(file)}"><pre><code>${text.split('\n').map(highlightPythonLine).join('\n')}</code></pre></div>
    </details>`).join('\n')}
    ${w.linked.length ? `<h3 class="subhead">More files on GitHub</h3>
    <dl class="file-map part-links">
      ${w.linked.map(({ file, role, length, url }) => `<div><dt><a class="inline-link" href="${url}" target="_blank" rel="noopener noreferrer"><code>${escapeHtml(file)}</code></a></dt><dd>${escapeHtml(role)} <span class="mono soft-meta">${sourceSize(length)}</span></dd></div>`).join('\n      ')}
    </dl>` : ''}
  </section>`
}

function renderWalkthroughHtml({ released, walkthrough, allWalkthroughs, indexable, figure, cssFiles, jsFile }) {
  const w = walkthrough
  const pos = allWalkthroughs.findIndex(item => item.slug === w.slug)
  const prev = allWalkthroughs[(pos - 1 + allWalkthroughs.length) % allWalkthroughs.length]
  const next = allWalkthroughs[(pos + 1) % allWalkthroughs.length]

  const ldDescription = w.slug === 'pumpvault' && figure
    ? `${w.seoDescription} Covers the Pump Vault environment only (Apache-2.0 code, CC0-1.0 art); excludes the separate Bane fan-art character.`
    : w.seoDescription

  const jsonLd = {
    '@context': 'https://schema.org',
    '@graph': [
      {
        '@type': 'BreadcrumbList',
        itemListElement: [
          { '@type': 'ListItem', position: 1, name: 'Greenware', item: `${ORIGIN}/` },
          { '@type': 'ListItem', position: 2, name: 'Code walkthroughs', item: `${ORIGIN}/code/` },
          { '@type': 'ListItem', position: 3, name: w.title, item: w.url },
        ],
      },
      {
        '@type': 'SoftwareSourceCode',
        name: `${w.title} · Greenware Python example`,
        description: ldDescription,
        url: w.url,
        image: `${ORIGIN}/stills/${w.still}.webp`,
        programmingLanguage: 'Python',
        runtimePlatform: ['Windows', 'macOS', 'Linux'],
        codeRepository: `${REPO_TREE}examples/${w.workshop}`,
        license: LICENSE_CODE_URL,
        keywords: w.entry.tags.join(', '),
        creator: { '@type': 'Organization', name: 'Instrukt Labs', url: `${ORIGIN}/` },
        isPartOf: { '@type': 'CollectionPage', url: `${ORIGIN}/code/`, name: 'Greenware code walkthroughs' },
      },
    ],
  }

  const srcsetAttr = w.srcset.length > 1
    ? ` srcset="${w.srcset.map(name => `/stills/${name}.webp ${name.split('-').at(-1)}w`).join(', ')}" sizes="(max-width: 900px) 92vw, 48vw"`
    : ''

  const modelTable = w.slug === 'aurelian'
    ? `<div class="table-scroll" tabindex="0" role="region" aria-label="Aurelian six-arch vs three-arch build measurements">
        <table class="data-table">
          <thead>
            <tr>
              <th scope="col">Build variant</th>
              <th scope="col">Triangles</th>
              <th scope="col">Mesh primitives</th>
              <th scope="col">Optimized GLB</th>
              <th scope="col">Art license</th>
              <th scope="col">Download</th>
            </tr>
          </thead>
          <tbody>
            ${w.models.map(m => `<tr>
              <th scope="row">${escapeHtml(m.label)}</th>
              <td>${formatNumber(m.data.triangles)}</td>
              <td>${formatNumber(m.data.primitives)}</td>
              <td>${formatMb(m.data.bytes)}</td>
              <td><span class="pill pill-art">CC0-1.0</span></td>
              <td><a class="inline-link" download="${m.download}" href="/models/${m.data.file}">Download GLB</a></td>
            </tr>`).join('\n            ')}
          </tbody>
        </table>
      </div>`
    : `<div class="model-strip">
        ${w.models.map(m => `<div class="model-stat">
          <div>
            <strong>${escapeHtml(m.label)}</strong>
            <div class="mono soft-meta">${formatNumber(m.data.triangles)} triangles · ${formatNumber(m.data.primitives)} primitives · ${formatMb(m.data.bytes)}</div>
          </div>
          <div class="actions">
            <span class="pill pill-art">CC0-1.0 art</span>
            ${m.download ? `<a class="button line-button" download="${m.download}" href="/models/${m.data.file}">${svgIcon('down')} Download GLB</a>`
              : m.inspect ? `<a class="button line-button" href="${m.inspect}">Open in the gallery ${svgIcon('up')}</a>` : ''}
          </div>
        </div>`).join('\n        ')}
        ${w.modelNote ? `<p class="fine">${escapeHtml(w.modelNote)}</p>` : ''}
      </div>`

  const fanArtBanner = w.fanArtCallout && figure
    ? `<aside class="callout-fanart" role="note" aria-label="Character exclusion and fan-art notice">
        <div class="mono">Fan-art notice · Not CC0 · Not Apache-2.0</div>
        <h3>${escapeHtml(w.fanArtCallout.heading)}</h3>
        <p>${escapeHtml(w.fanArtCallout.body)}</p>
        <p class="fine">${escapeHtml(w.fanArtCallout.alternativeText)} ${(({ command, url }) => command ? `<code>${escapeHtml(command)}</code>` : `<a class="inline-link" href="${url}">Read ${escapeHtml(w.fanArtCallout.alternativeId)} on GitHub</a>`)(alternative(w.fanArtCallout.alternativeId))}</p>
      </aside>`
    : ''

  const excerptCards = w.excerpts.map((ex, idx) => {
    const fileUrl = `${REPO_BLOB}examples/${ex.file}${ex.githubAnchor}`
    return `<article class="code-card" id="excerpt-${idx + 1}">
      <header class="code-card-head">
        <div class="code-file-meta">
          <span class="mono code-step">0${idx + 1}</span>
          <h3>${escapeHtml(ex.title)}</h3>
          <div class="code-path">
            <a class="inline-link mono" href="${fileUrl}" target="_blank" rel="noopener noreferrer">examples/${escapeHtml(ex.file)} · ${ex.rangeLabel} ${svgIcon('up')}</a>
          </div>
        </div>
        <div class="code-tools">
          ${renderCopyButton(ex.text, `Copy Python excerpt from examples/${ex.file} (${ex.rangeLabel})`, 'Code')}
        </div>
      </header>
      <p class="code-summary">${escapeHtml(ex.summary)}</p>
      <div class="code-scroll" tabindex="0" role="region" aria-label="Python source: examples/${escapeHtml(ex.file)} ${ex.rangeLabel}">
        <pre><code>${ex.html}</code></pre>
      </div>
      ${ex.annotations.length ? `<dl class="annotations">
        ${ex.annotations.map(a => `<div><dt class="mono">${formatAnnotationLines(a)}</dt><dd>${escapeHtml(a.text)}</dd></div>`).join('\n        ')}
      </dl>` : ''}
    </article>`
  }).join('\n')

  const mainHtml = `
      <nav class="crumbs" aria-label="Breadcrumb">
        <a href="/">Gallery</a><span aria-hidden="true">/</span><a href="/code/">Code</a><span aria-hidden="true">/</span><span aria-current="page">${escapeHtml(w.title)}</span>
      </nav>

      <section class="project-hero">
        <div class="project-copy">
          <div class="overline">${escapeHtml(w.overline)}</div>
          <h1>${w.headline}</h1>
          <p class="lead">${escapeHtml(w.summary)}</p>
          <div class="badge-row">
            <span class="pill pill-code">Apache-2.0 code</span>
            <span class="pill pill-art">CC0-1.0 original art</span>
            <span class="mono soft-meta">${w.workshopFiles.length} workshop files</span>
          </div>
          <div class="actions">
            ${w.liveLinks.map(l => `<a class="${l.primary ? 'button primary' : 'text-link'}" href="${l.href}">${escapeHtml(l.label)} ${svgIcon(l.primary ? 'arrow' : 'up')}</a>`).join('\n            ')}
            <a class="text-link" href="#parts">All Python files</a>
            <a class="text-link" href="${w.markdownPath}">Read as Markdown</a>
          </div>
        </div>
        <figure class="project-frame">
          <img src="/stills/${w.still}.webp"${srcsetAttr} width="${w.stillWidth}" height="${w.stillHeight}" alt="${escapeHtml(w.stillAlt)}" />
          <figcaption>${escapeHtml(w.stillCaption)}</figcaption>
        </figure>
      </section>

      ${fanArtBanner}
      ${renderParts(w)}

      <section class="ruled code-section" id="one-edit" aria-labelledby="edit-heading">
        <div class="section-intro">
          <div class="overline">One meaningful edit</div>
          <h2 id="edit-heading">${escapeHtml(w.edit.heading)}</h2>
          <p class="mono soft-meta">Edit site: <code>${escapeHtml(w.edit.location)}</code> · parameter <code>${escapeHtml(w.edit.parameter)}</code></p>
        </div>
        <div class="compare-grid">
          <div class="compare-box">
            <div class="mono">${escapeHtml(w.edit.originalLabel)}</div>
            <p>${escapeHtml(w.edit.originalDetail)}</p>
          </div>
          <div class="compare-box compare-changed">
            <div class="mono">${escapeHtml(w.edit.changedLabel)}</div>
            <p>${escapeHtml(w.edit.changedDetail)}</p>
          </div>
        </div>
        ${modelTable}
        <div class="fixed-box">
          <h3>What stays fixed across the edit</h3>
          <ul>
            ${w.edit.fixed.map(item => `<li>${escapeHtml(item)}</li>`).join('\n            ')}
          </ul>
        </div>
      </section>

      <section class="ruled code-section" id="source" aria-labelledby="source-heading">
        <div class="section-intro">
          <div class="overline">Verified source excerpts</div>
          <h2 id="source-heading">Where to <em>make a change.</em></h2>
          <p>These excerpts are extracted directly from <code>examples/${escapeHtml(w.workshop)}/</code> at build time and verified against exact line anchors. Highlighted lines mark the edit hooks.${released ? '' : ' GitHub source links require private repository access until public launch.'}</p>
        </div>
        <div class="excerpt-stack">
          ${excerptCards}
        </div>
      </section>

      <section class="ruled code-section" id="run-locally" aria-labelledby="run-heading">
        <div class="section-intro">
          <div class="overline">Copy &amp; rebuild locally</div>
          <h2 id="run-heading">Run the same build <em>from the CLI.</em></h2>
          <p>${w.copyCommand ? `These commands work identically in an activated Greenware virtual environment on Windows (PowerShell 7), macOS (zsh) and Linux (bash).${released ? '' : ' Use your supplied preview wheel or trusted checkout — the public package name is reserved.'}` : escapeHtml(WAITING_NOTE)}</p>
        </div>
        ${w.copyCommand ? `<div class="cmd-stack">
          ${w.edit.commands.map(c => renderCommandBlock(c.label, c.cmd)).join('\n          ')}
        </div>` : `<div class="actions"><a class="button line-button" href="${w.githubDir}" target="_blank" rel="noopener noreferrer">Open examples/${escapeHtml(w.workshop)} on GitHub ${svgIcon('up')}</a></div>`}

        <div class="meta-columns">
          <div class="meta-card">
            <h3>Requirements &amp; boundaries</h3>
            <ul>
              ${w.requirements.map(r => `<li>${escapeHtml(r)}</li>`).join('\n              ')}
            </ul>
            <p class="fine">${escapeHtml(w.viewerNote)}</p>
          </div>
          <div class="meta-card">
            <h3>Workshop layout (<code>examples/${escapeHtml(w.workshop)}/</code>)</h3>
            <dl class="file-map">
              ${w.filesOverview.map(([file, role]) => `<div><dt><code>${escapeHtml(file)}</code></dt><dd>${escapeHtml(role)}</dd></div>`).join('\n              ')}
            </dl>
            <p class="fine"><a class="inline-link" href="${w.githubDir}" target="_blank" rel="noopener noreferrer">Browse examples/${escapeHtml(w.workshop)} on GitHub${released ? '' : ' (private preview)'} ${svgIcon('up')}</a></p>
          </div>
        </div>
      </section>

      <section class="ruled code-section" id="reuse" aria-labelledby="reuse-heading">
        <div class="meta-columns">
          <div class="meta-card">
            <div class="overline">Reuse terms</div>
            <h2 id="reuse-heading" class="compact-h2">License &amp; rights</h2>
            <ul>
              <li><strong>Core &amp; Python examples:</strong> <a class="inline-link" href="${LICENSE_CODE_URL}" target="_blank" rel="noopener noreferrer">Apache-2.0</a> (Instrukt Labs). The optional Blender add-on uses GPL-3.0-or-later.</li>
              <li><strong>Original ${escapeHtml(w.title)} showcase GLB${w.models.length > 1 ? 's' : ''}:</strong> <a class="inline-link" href="${LICENSE_ART_URL}" target="_blank" rel="noopener noreferrer">CC0-1.0 Universal</a> — copy, modify, combine or use commercially without credit.</li>
              <li><strong>Excluded from CC0-1.0:</strong> Brand marks including the Sprout logo, third-party dependencies in <a class="inline-link" href="/identity/notices.txt">/identity/notices.txt</a>, presentation films/audio${figure ? ', and the third-party fan-art character Bane (also excluded from Apache-2.0)' : ''}.</li>
            </ul>
          </div>
          <div class="meta-card">
            <div class="overline">Contribute</div>
            <h2 class="compact-h2">Improve this example</h2>
            <p>Found a cleaner geometry check, a clearer comment or an importer regression on Windows, macOS or Linux? Send a focused change with a before/after view.</p>
            <div class="actions">
              <a class="button line-button" href="${CONTRIBUTE_URL}" target="_blank" rel="noopener noreferrer">Read CONTRIBUTING.md ${svgIcon('up')}</a>
              <a class="text-link" href="/code/">All code walkthroughs</a>
            </div>
          </div>
        </div>
      </section>

      <nav class="ruled pager" aria-label="More code walkthroughs">
        <a class="pager-link" href="${prev.path}"><span class="mono">Previous walkthrough</span><strong>${svgIcon('left')} ${escapeHtml(prev.title)}</strong></a>
        <a class="pager-link pager-next" href="${next.path}"><span class="mono">Next walkthrough</span><strong>${escapeHtml(next.title)} ${svgIcon('right')}</strong></a>
      </nav>`

  return renderShell({
    title: `${w.title} · Python code walkthrough · Greenware`,
    description: w.seoDescription,
    canonical: w.url,
    ogType: 'article',
    indexable,
    jsonLd,
    alternateMd: w.markdownPath,
    cssFiles,
    jsFile,
    activeNav: 'code',
    mainHtml,
  })
}

function render404Html({ walkthroughs, exampleCount, indexable, cssFiles, jsFile }) {
  const mainHtml = `
      <section class="not-found">
        <div class="overline">404 · Page not found</div>
        <h1>That route isn’t in <em>this workshop.</em></h1>
        <p class="lead">The interactive 3D gallery, all ${spelled(walkthroughs.length)} Python code walkthroughs and the machine-readable example index are linked directly below.</p>
        <div class="actions">
          <a class="button primary" href="/">Return to the gallery ${svgIcon('arrow')}</a>
          <a class="button line-button" href="/code/">Browse code walkthroughs ${svgIcon('up')}</a>
        </div>
        <div class="not-found-links ruled">
          <div class="mono">Direct routes</div>
          <ul>
            ${walkthroughs.map(w => `<li><a class="inline-link" href="${w.path}">${escapeHtml(w.title)}</a> — ${escapeHtml(w.summary)}</li>`).join('\n            ')}
            <li><a class="inline-link" href="/llms.txt">/llms.txt</a> — Plain-text guide for tools and AI agents</li>
            <li><a class="inline-link" href="/examples-index.v1.json">/examples-index.v1.json</a> — Machine-readable catalog of all ${exampleCount} examples</li>
          </ul>
        </div>
      </section>`

  return renderShell({
    title: 'Page not found · Greenware',
    description: 'The requested Greenware page could not be found. Browse the 3D gallery or Python code walkthroughs instead.',
    canonical: null,
    indexable,
    forceNoindex: true,
    jsonLd: null,
    alternateMd: null,
    cssFiles,
    jsFile,
    activeNav: '',
    mainHtml,
  })
}

function renderCodeIndexMarkdown({ released, walkthroughs, index, figure }) {
  const techniques = index.examples.filter(e => e.tags.includes('technique') && packaged(e))
  const lines = [
    '# Greenware · Code Walkthroughs',
    '',
    `Canonical URL: ${ORIGIN}/code/`,
    `Machine-readable catalog: ${ORIGIN}/examples-index.v1.json`,
    `Plain-text directory: ${ORIGIN}/llms.txt`,
    '',
    released ? 'Greenware by Instrukt Labs is an open source Python tool for building and revising 3D game assets.' : 'Greenware builds 3D game assets as Python programs (Instrukt Labs). Status: private preview — use a supplied wheel or trusted checkout; the public package name is reserved and repository links require private access until public release.',
    '',
    '## Licensing',
    '',
    '- Core & Python examples: Apache-2.0. Optional Blender add-on: GPL-3.0-or-later.',
    '- Five original showcase GLBs (Aurelian 6-arch, Aurelian 3-arch, Meridian Anchorage, Gallery of Tides, Pump Vault environment): CC0-1.0 Universal',
    '- Dove Wash with its Kestrel motorcycle: CC0-1.0 Universal',
    '- Saltline town and its characters Redline and Afterglow: CC0-1.0 Universal',
    '- Models of the other examples, except the cast emblem, which is a Greenware brand mark: CC0-1.0 Universal',
  ]
  if (figure) {
    lines.push(`- Pump Vault character (Bane): ${BANE_NOTICE}`)
  }
  lines.push('', '## Showcase Walkthroughs', '')
  for (const w of walkthroughs) {
    const m = w.models[0].data
    lines.push(
      `### ${w.title}`,
      `- HTML walkthrough: ${w.url}`,
      `- Markdown walkthrough: ${w.markdownUrl}`,
      w.copyCommand ? `- Copy command: \`${w.copyCommand}\`` : `- Availability: ${WAITING_NOTE} ${w.githubDir}`,
      `- Key edit: ${w.edit.heading} (\`${w.edit.location}\`)`,
      `- ${w.models[0].download ? 'Optimized GLB' : 'Site model'}: ${formatNumber(m.triangles)} triangles, ${formatMb(m.bytes)} (CC0-1.0)`,
      `- Summary: ${w.summary}`,
    )
    if (w.slug === 'pumpvault' && figure) {
      lines.push(`- Live scene character note: The live 3D scene includes Bane separately. ${BANE_NOTICE}`)
    }
    lines.push('')
  }
  lines.push('## Technique Studies', '')
  for (const t of techniques) {
    const req = t.requires?.length ? ` [requires: ${t.requires.join(', ')}]` : ''
    lines.push(`- **${t.title}** (\`${t.id}\`${req}): ${t.description} Edit: ${t.edit} — \`greenware examples --copy ${t.id} --out programs\``)
  }
  lines.push(
    '',
    '## Platform Notes',
    '',
    '- Greenware runs on Windows, macOS and Linux using the same Python source, CLI and project format.',
    '- Native wheels cover x86-64 Windows and compatible x86-64 Linux systems. On macOS, pip selects the portable wheel.',
    '- Roblox Studio runs on Windows and macOS only (not Linux). s&box editor checks are Windows-verified (not macOS); static ModelDoc export (`greenware importers --sbox <bundle>`) needs no editor.',
    '',
  )
  return lines.join('\n')
}

function renderWalkthroughMarkdown({ released, walkthrough, figure }) {
  const w = walkthrough
  const lines = [
    `# ${w.title} · Greenware Python Walkthrough`,
    '',
    `Canonical URL: ${w.url}`,
    `Workshop directory: examples/${w.workshop}/ (${w.workshopFiles.length} files)`,
    `Example ID: ${w.exampleId}`,
    `Code license: Apache-2.0 (${LICENSE_CODE_URL})`,
    `Original showcase art license: CC0-1.0 (${LICENSE_ART_URL})`,
    '',
    w.summary,
    '',
  ]
  if (w.fanArtCallout && figure) {
    lines.push(
      '> **Fan-art notice (not CC0, not Apache-2.0):** ' + w.fanArtCallout.body,
      '> ' + w.fanArtCallout.alternativeText + (({ command, url }) => command ? ` (\`${command}\`)` : ` [Read ${w.fanArtCallout.alternativeId} on GitHub](${url})`)(alternative(w.fanArtCallout.alternativeId)),
      '',
    )
  }
  lines.push(
    `## One Meaningful Edit: ${w.edit.heading}`,
    '',
    `- Location: \`${w.edit.location}\` (parameter \`${w.edit.parameter}\`)`,
    `- **${w.edit.originalLabel}:** ${w.edit.originalDetail}`,
    `- **${w.edit.changedLabel}:** ${w.edit.changedDetail}`,
    '',
    w.modelNote ? '### Site Model Measurements (CC0-1.0)' : '### Optimized GLB Measurements (CC0-1.0)',
    '',
  )
  for (const m of w.models) {
    lines.push(`- **${m.label}:** ${formatNumber(m.data.triangles)} triangles, ${m.data.primitives} primitives, ${formatMb(m.data.bytes)}${m.download ? ` — ${ORIGIN}/models/${m.data.file}` : m.inspect ? `. Inspect: ${ORIGIN}${m.inspect}` : ''}`)
  }
  if (w.modelNote) lines.push('', w.modelNote)
  lines.push('', '### What Stays Fixed', '')
  for (const item of w.edit.fixed) lines.push(`- ${item}`)

  lines.push('', '## Verified Source Excerpts', '')
  for (const ex of w.excerpts) {
    lines.push(
      `### ${ex.title}`,
      `Source: \`examples/${ex.file}\` (${ex.rangeLabel}) · ${REPO_BLOB}examples/${ex.file}${ex.githubAnchor}`,
      '',
      ex.summary,
      '',
      '```python',
      ex.text,
      '```',
      '',
    )
    for (const a of ex.annotations) {
      lines.push(`- ${formatAnnotationLines(a)}: ${a.text}`)
    }
    lines.push('')
  }

  lines.push('## Copy and Rebuild Locally', '')
  if (w.copyCommand) {
    lines.push('Run inside an activated Greenware virtual environment on Windows (PowerShell 7), macOS (zsh) or Linux (bash):', '')
    lines.push('```sh')
    for (const c of w.edit.commands) lines.push(`# ${c.label}\n${c.cmd}`)
    lines.push('```', '', `Source folder: ${w.githubDir}`)
  } else lines.push(`${WAITING_NOTE} ${w.githubDir}`)
  lines.push('', '## Requirements & Notes', '')
  for (const r of w.requirements) lines.push(`- ${r}`)
  lines.push(`- ${w.viewerNote}`, `- Contribute: ${CONTRIBUTE_URL}`, '')
  return lines.join('\n')
}

export function buildLlmsTxt({ released, walkthroughs, index, figure }) {
  const techniques = index.examples.filter(e => e.tags.includes('technique') && packaged(e))
  const lines = [
    '# Greenware',
    '',
    '> Build 3D game assets as Python programs, inspect them and bring revisions back into your game without losing editor edits. Made by Instrukt Labs.',
    '',
    '## Status and Setup',
    '',
    released ? '- Open source. The core uses Apache-2.0. The optional Blender add-on uses GPL-3.0-or-later.' : '- Release status: private preview. The public PyPI package name is reserved and public index installation is not live yet. Repository links require private access until public launch.',
    released ? '- Greenware ' + version + ' on PyPI (`python -m pip install greenware`).' : '- Install from a supplied wheel (`' + installCommand(false) + '`) or a trusted checkout (`uv sync --locked --python 3.13 --all-extras --all-groups`).',
    '- Platforms: Windows, macOS and Linux use the same Python source, CLI and workspace layout. Native wheels cover x86-64 Windows and compatible x86-64 Linux systems. On macOS, pip selects the portable wheel.',
    '- Editor caveats: three.js, Godot, Blender, Unity and Unreal support Windows, macOS and Linux (vendor requirements apply; macOS imports are pending verification). Roblox Studio runs on Windows and macOS only (not Linux). s&box editor compile checks are Windows-verified (not macOS), while static ModelDoc export (`greenware importers --sbox <bundle>`) needs no editor.',
    '',
    '## Licensing and Fan-Art Notice',
    '',
    `- Software and Python example programs: Apache-2.0 (${LICENSE_CODE_URL})`,
    `- Original showcase GLBs (Aurelian 6-arch, Aurelian 3-arch, Meridian Anchorage, Gallery of Tides, Pump Vault environment): CC0-1.0 Universal (${LICENSE_ART_URL})`,
    `- Dove Wash with its Kestrel motorcycle: CC0-1.0 Universal (${LICENSE_ART_URL})`,
    `- Saltline town and its characters Redline and Afterglow: CC0-1.0 Universal (${LICENSE_ART_URL})`,
    `- Models of the other examples, except the cast emblem, which is a Greenware brand mark: CC0-1.0 Universal (${LICENSE_ART_URL})`,
    `- Third-party notices and fonts: ${ORIGIN}/identity/notices.txt`,
  ]
  if (figure) {
    lines.push(
      `- Pump Vault character (Bane): ${BANE_NOTICE}`,
      '- Editable rigged character alternative: `greenware examples --copy example:surveyor --out programs` (program Apache-2.0, model CC0-1.0).',
    )
  }
  lines.push(
    '',
    '## Code Walkthroughs',
    '',
    `- [Documentation](${ORIGIN}/docs/) ([Markdown](${ORIGIN}/docs.md)): CLI, Python SDK, MCP and revision workflow.`,
    `- [Code gallery overview](${ORIGIN}/code/) ([Markdown](${ORIGIN}/code.md)): Annotated source guide for all ${spelled(walkthroughs.length)} showcase programs and ${spelled(techniques.length)} technique studies.`,
  )
  for (const w of walkthroughs) {
    lines.push(
      `- [${w.title}](${w.url}) ([Markdown](${w.markdownUrl})): ${w.summary} ${w.copyCommand ? `Copy: \`${w.copyCommand}\`` : WAITING_NOTE}`,
    )
  }
  lines.push(
    '',
    '## Machine-Readable Index',
    '',
    `- [Examples index v1 (JSON)](${ORIGIN}/examples-index.v1.json): Structured catalog of all ${index.examples.length} examples with CLI copy commands, required extras, GLB metadata, licenses and OS/editor support matrix.`,
    '',
    '## Technique Studies (Quick Copy)',
    '',
  )
  for (const t of techniques) {
    const req = t.requires?.length ? ` (requires: ${t.requires.join(', ')})` : ''
    lines.push(`- ${t.title}${req}: \`greenware examples --copy ${t.id} --out programs\` — ${t.description}`)
  }
  lines.push(
    '',
    '## Interactive Gallery and Contributions',
    '',
    `- [Interactive 3D gallery](${ORIGIN}/): Playable scenes, live renderer counters, same-camera Aurelian 3-arch vs 6-arch comparison and optimized GLB downloads.`,
    `- [Contributing guide](${CONTRIBUTE_URL}): Bug reports, focused examples and importer fixes.`,
    '',
  )
  return lines.join('\n')
}

const unavailable = row => ({
  availability: `Not in Greenware ${version}. Read it in the repository until the next release.`,
  sourceUrl: `${REPO_BLOB}examples/${row.entry}`,
})

export function buildExamplesIndexJson({ released, walkthroughs, index, models, figure }) {
  const byExampleId = new Map(walkthroughs.map(w => [w.exampleId, w]))
  const categoryOf = tags =>
    tags.includes('showcase') ? 'showcase' : tags.includes('technique') ? 'technique' : 'component'

  const downloads = [
    { id: 'aurelian', label: 'Aurelian · six arches', filename: 'aurelian.glb', url: `${ORIGIN}/models/${models.aurelian.file}`, license: 'CC0-1.0', licenseUrl: LICENSE_ART_URL, walkthroughUrl: `${ORIGIN}/code/aurelian/`, exampleId: 'example:aurelian', ...models.aurelian },
    { id: 'sparse', label: 'Aurelian · three arches', filename: 'aurelian-three.glb', url: `${ORIGIN}/models/${models.sparse.file}`, license: 'CC0-1.0', licenseUrl: LICENSE_ART_URL, walkthroughUrl: `${ORIGIN}/code/aurelian/`, exampleId: 'example:aurelian', ...models.sparse },
    { id: 'dock', label: 'Meridian Anchorage', filename: 'meridian-anchorage.glb', url: `${ORIGIN}/models/${models.dock.file}`, license: 'CC0-1.0', licenseUrl: LICENSE_ART_URL, walkthroughUrl: `${ORIGIN}/code/berth/`, exampleId: 'example:berth', ...models.dock },
    { id: 'tides', label: 'Gallery of Tides', filename: 'gallery-of-tides.glb', url: `${ORIGIN}/models/${models.tides.file}`, license: 'CC0-1.0', licenseUrl: LICENSE_ART_URL, walkthroughUrl: `${ORIGIN}/code/gallery/`, exampleId: 'example:gallery/tides', ...models.tides },
    { id: 'vault', label: 'The Pump Vault (environment)', filename: 'pump-vault.glb', url: `${ORIGIN}/models/${models.vault.file}`, license: 'CC0-1.0', licenseUrl: LICENSE_ART_URL, walkthroughUrl: `${ORIGIN}/code/pumpvault/`, exampleId: 'example:pumpvault', ...models.vault },
  ]
  if (figure) {
    downloads.push({
      id: 'figure',
      label: 'Bane (third-party fan art)',
      filename: 'bane.glb',
      url: `${ORIGIN}/models/${models.figure.file}`,
      license: null,
      licenseUrl: null,
      fanArt: true,
      excludedFrom: ['CC0-1.0', 'Apache-2.0'],
      notice: BANE_NOTICE,
      sourceAvailable: true,
      exampleId: 'example:bane',
      ...models.figure,
    })
  }

  return JSON.stringify(
    {
      schema: 'greenware.examples-index.v1',
      origin: ORIGIN,
      publisher: 'Instrukt Labs',
      version,
      releaseStatus: released ? 'published' : 'private-preview',
      installNote:
        released ? installCommand(true) : 'Public PyPI package name is reserved; public index installation is not live yet. Install from a supplied wheel or trusted checkout.',
      llmsTxt: `${ORIGIN}/llms.txt`,
      codeGalleryUrl: `${ORIGIN}/code/`,
      contributeUrl: CONTRIBUTE_URL,
      noticesUrl: `${ORIGIN}/identity/notices.txt`,
      licensing: {
        software: 'Apache-2.0',
        blenderAddon: 'GPL-3.0-or-later',
        softwareLicenseUrl: LICENSE_CODE_URL,
        originalShowcaseArt: 'CC0-1.0',
        originalShowcaseArtUrl: LICENSE_ART_URL,
        exclusions: [
          ...(figure ? [`Bane (Pump Vault character): ${BANE_NOTICE}`] : []),
          'Brand marks including the Sprout logo and the cast emblem example',
          'Supplied references and presentation films and audio',
        ],
      },
      platforms: {
        supportedOs: ['Windows', 'macOS', 'Linux'],
        verifiedInstallHosts: ['Windows (x86-64)', 'Linux (x86-64)', 'macOS (arm64)'],
        pendingHostVerification: ['macOS (Intel)'],
        note: 'Greenware uses the same Python source, CLI and workspace layout on Windows, macOS and Linux. On macOS, pip selects the portable wheel.',
        editors: PLATFORM_MATRIX,
      },
      walkthroughs: walkthroughs.map(w => ({
        slug: w.slug,
        title: w.title,
        exampleId: w.exampleId,
        workshop: w.workshop,
        htmlUrl: w.url,
        markdownUrl: w.markdownUrl,
        copyCommand: w.copyCommand,
        ...(w.copyCommand ? {} : unavailable(w.entry)),
        editSummary: w.edit.heading,
        editLocation: w.edit.location,
        codeLicense: 'Apache-2.0',
        artLicense: 'CC0-1.0',
        sources: [
          ...w.sources.map(src => ({ file: src.file, url: w.url + "#" + src.id })),
          ...w.linked.map(({ file, url }) => ({ file, url })),
        ],
        excerpts: w.excerpts.map(ex => ({
          file: `examples/${ex.file}`,
          startLine: ex.start,
          endLine: ex.end,
          sha256: ex.sha256,
        })),
      })),
      downloads,
      examples: index.examples.map(row => {
        const walkthrough = byExampleId.get(row.id)
        return {
          id: row.id,
          title: row.title,
          category: categoryOf(row.tags),
          entry: `examples/${row.entry}`,
          copyCommand: copyCommand(row),
          ...(packaged(row) ? {} : unavailable(row)),
          description: row.description,
          edit: row.edit,
          ...(row.note ? { note: row.note } : {}),
          requires: row.requires ?? [],
          tags: row.tags,
          ...(walkthrough ? { walkthroughUrl: walkthrough.url, markdownUrl: walkthrough.markdownUrl } : {}),
        }
      }),
    },
    null,
    2,
  ) + '\n'
}

export function buildRobotsTxt({ indexable }) {
  if (!indexable) {
    return 'User-agent: *\nDisallow: /\n'
  }
  return `User-agent: *\nAllow: /\n\nSitemap: ${ORIGIN}/sitemap.xml\n`
}

export function buildSitemapXml(walkthroughs, workshops = false) {
  const urls = [`${ORIGIN}/`, `${ORIGIN}/docs/`, `${ORIGIN}/code/`, ...walkthroughs.map(w => w.url),
    ...sitePages(workshops).map(page => `${ORIGIN}/${page}/`)]
  return [
    '<?xml version="1.0" encoding="UTF-8"?>',
    '<urlset xmlns="http://www.sitemaps.org/schemas/sitemap/0.9">',
    ...urls.map(loc => `  <url><loc>${loc}</loc></url>`),
    '</urlset>',
    '',
  ].join('\n')
}

/** The pages with an index.html of their own. Dove Wash needs the reviewed workshops. */
export const sitePages = workshops => ['gallery', 'examples', 'saltline', 'crowd', ...(workshops ? ['dove'] : [])]
const POLISHED = ['aurelian', 'berth', 'gallery', 'pumpvault', 'saltline', 'dove']

/** The library and play pages share the header, footer, search and sharing tags of the rest of the site. */
export function enrichPageHtml(html, page, { indexable, figure = true, examplesRoot = EXAMPLES_ROOT } = {}) {
  const title = html.match(/<title>([^<]+)<\/title>/)?.[1]
  const description = html.match(/<meta name="description" content="([^"]+)"/)?.[1]
  if (!title || !description) throw Error(`The ${page} page needs a title and a description`)
  const canonical = `${ORIGIN}/${page}/`, library = page === 'gallery' || page === 'examples'
  const head = [
    robotsMeta(indexable),
    '<meta name="theme-color" content="#f8f7f2" />',
    `<link rel="canonical" href="${canonical}" />`,
    '<link rel="icon" type="image/svg+xml" href="/identity/sprout.svg" />',
    '<meta property="og:type" content="website" />',
    '<meta property="og:site_name" content="Greenware" />',
    `<meta property="og:title" content="${title}" />`,
    `<meta property="og:description" content="${description}" />`,
    `<meta property="og:url" content="${canonical}" />`,
    shareMeta,
    '<meta name="twitter:card" content="summary_large_image" />',
    `<meta name="twitter:title" content="${title}" />`,
    `<meta name="twitter:description" content="${description}" />`,
    jsonLdScript({
      '@context': 'https://schema.org', '@type': library ? 'CollectionPage' : 'WebPage', name: title, description,
      url: canonical, isPartOf: { '@type': 'WebSite', name: 'Greenware', url: `${ORIGIN}/` },
      publisher: { '@type': 'Organization', name: 'Instrukt Labs', url: `${ORIGIN}/` },
    }),
  ].join('\n')
  // Without scripts the library is still a list of programs to read.
  const rows = shownExamples(readExampleIndex(examplesRoot), figure).examples
    .filter(e => page === 'examples' || POLISHED.includes(e.entry.split('/')[0]))
  const list = `<noscript><p>The 3D views need JavaScript. Every program is on GitHub, with <a href="/code/">annotated walkthroughs</a> of the main scenes.</p><ul>
${rows.map(e => `<li><a href="${REPO_BLOB}examples/${e.entry}">${escapeHtml(e.title)}</a> ${escapeHtml(e.description)}</li>`).join('\n')}
</ul></noscript>`
  return html
    .replace('<!--HEAD_SEO-->', () => head)
    .replace('<!--STATIC_MASTHEAD-->', () => renderMasthead(page))
    .replace('<!--STATIC_FOOTER-->', () => renderFooter())
    .replace('<!--STATIC_LIST-->', () => list)
}

// Static HTML enrichment for the homepage so /, cards, Aurelian comparison, engine handover,
// licensing, fan-art notice and JSON-LD are complete before any JS runs.
export function enrichHomeHtml(html, { released = false, indexable, figure = true, workshops = false, siteRoot = SITE_ROOT, examplesRoot = EXAMPLES_ROOT } = {}) {
  const models = readModelData(siteRoot)
  const walkthroughs = loadWalkthroughs({ examplesRoot, siteRoot, figure })
  const socialDesc = figure
    ? 'Walk through a vaulted observatory, explore a character rig and reshape a starship with a single line of Python.'
    : 'Walk through a vaulted observatory, inspect an orbital dry dock and reshape a starship with a single line of Python.'

  const homeLd = {
    '@context': 'https://schema.org',
    '@graph': [
      {
        '@type': 'Organization',
        name: 'Instrukt Labs',
        url: `${ORIGIN}/`,
      },
      {
        '@type': 'WebSite',
        name: 'Greenware',
        url: `${ORIGIN}/`,
        description:
          'Explore a working gallery of 3D game assets written in Python. Read annotated code walkthroughs, inspect interactive scenes and download optimized GLBs.',
        publisher: { '@type': 'Organization', name: 'Instrukt Labs', url: `${ORIGIN}/` },
      },
      {
        '@type': 'CollectionPage',
        name: 'Greenware · 3D models, written in Python',
        url: `${ORIGIN}/`,
        isPartOf: { '@type': 'WebSite', url: `${ORIGIN}/` },
        hasPart: [
          { '@type': 'CollectionPage', name: 'Code walkthroughs', url: `${ORIGIN}/code/` },
          ...walkthroughs.map(w => ({
            '@type': 'SoftwareSourceCode',
            name: w.title,
            url: w.url,
            programmingLanguage: 'Python',
            license: LICENSE_CODE_URL,
          })),
          {
            '@type': 'CreativeWork',
            name: 'Gallery of Tides (optimized GLB)',
            url: `${ORIGIN}/models/${models.tides.file}`,
            license: LICENSE_ART_URL,
          },
          {
            '@type': 'CreativeWork',
            name: 'Aurelian · six arches (optimized GLB)',
            url: `${ORIGIN}/models/${models.aurelian.file}`,
            license: LICENSE_ART_URL,
          },
          {
            '@type': 'CreativeWork',
            name: 'Aurelian · three arches (optimized GLB)',
            url: `${ORIGIN}/models/${models.sparse.file}`,
            license: LICENSE_ART_URL,
          },
          {
            '@type': 'CreativeWork',
            name: 'Meridian Anchorage (optimized GLB)',
            url: `${ORIGIN}/models/${models.dock.file}`,
            license: LICENSE_ART_URL,
          },
          {
            '@type': 'CreativeWork',
            name: 'The Pump Vault environment (optimized GLB)',
            url: `${ORIGIN}/models/${models.vault.file}`,
            license: LICENSE_ART_URL,
          },
          ...(figure
            ? [{
                '@type': 'CreativeWork',
                name: 'Bane (third-party fan-art runtime model)',
                description: BANE_NOTICE,
                url: `${ORIGIN}/models/${models.figure.file}`,
              }]
            : []),
        ],
      },
    ],
  }

  const headInject = [
    robotsMeta(indexable),
    `<link rel="canonical" href="${ORIGIN}/" />`,
    '<meta property="og:type" content="website" />',
    '<meta property="og:site_name" content="Greenware" />',
    `<meta property="og:description" content="${escapeHtml(socialDesc)}" />`,
    `<meta property="og:url" content="${ORIGIN}/" />`,
    shareMeta,
    '<meta name="twitter:card" content="summary_large_image" />',
    '<meta name="twitter:title" content="Greenware · 3D models, written in Python" />',
    `<meta name="twitter:description" content="${escapeHtml(socialDesc)}" />`,
    '<link rel="alternate" type="text/plain" href="/llms.txt" title="Greenware LLM directory" />',
    '<link rel="alternate" type="application/json" href="/examples-index.v1.json" title="Greenware examples index" />',
    jsonLdScript(homeLd),
  ].join('\n    ')

  const staticCards = [
    {
      key: 'aurelian',
      title: 'Aurelian',
      type: 'Spacecraft',
      still: 'aurelian-800',
      alt: 'An ivory ship with an open ribbed hull high above a blue planet',
      caption: 'Follow the gold ribs from the 1.87 km hull to the spires above the engines.',
      codePath: '/code/aurelian/',
      codeLabel: 'Code',
      license: 'CC0-1.0 art · Apache-2.0 code',
      fanArt: false,
      downloadFile: models.aurelian.file,
      downloadName: 'aurelian.glb',
      downloadLabel: 'GLB',
      downloadAria: 'Download Aurelian files',
    },
    ...(figure
      ? [{
          key: 'bane',
          title: 'Bane',
          type: 'Character · Fan art',
          still: 'bane-800',
          alt: 'A masked character in worn olive canvas beneath the warm lamps of a pump vault',
          caption: 'Inspect the mask and rig, then take control on the wet floor of the pump vault.',
          codePath: '/code/pumpvault/',
          codeLabel: 'Vault code',
          license: 'Fan art · Excluded from CC0 & Apache-2.0 (vault CC0-1.0)',
          fanArt: true,
          downloadFile: models.vault.file,
          downloadName: 'pump-vault.glb',
          downloadLabel: 'Vault GLB',
          downloadAria: 'Download The Pump Vault environment GLB (CC0-1.0)',
        }]
      : []),
    {
      key: 'tides',
      title: 'Gallery of Tides',
      type: 'Architecture',
      still: 'tides-800',
      alt: 'Two carved lions and an armillary sphere inside a vaulted marble gallery',
      caption: 'Climb the steps to the brass sun. Follow the colonnade outside to the quay.',
      codePath: '/code/gallery/',
      codeLabel: 'Code',
      license: 'CC0-1.0 art · Apache-2.0 code',
      fanArt: false,
      downloadFile: models.tides.file,
      downloadName: 'gallery-of-tides.glb',
      downloadLabel: 'GLB',
      downloadAria: 'Download Gallery of Tides files',
    },
  ].map(c => `<article class="entry">
            <a href="#view/${c.key}/inspect" aria-label="Inspect ${escapeHtml(c.title)}">
              <div class="picture">
                <img src="/stills/${c.still}.webp" alt="${escapeHtml(c.alt)}" width="800" height="564" loading="lazy">
                <span class="chip">${escapeHtml(c.type)}</span>
              </div>
              <h3>${escapeHtml(c.title)} ${svgIcon('up')}</h3>
            </a>
            <p>${escapeHtml(c.caption)}</p>
            <p class="license-note${c.fanArt ? ' fanart' : ''}">${escapeHtml(c.license)}</p>
            <div class="entry-meta">
              <a class="text-link" href="#view/${c.key}/inspect">View in 3D ${svgIcon('arrow')}</a>
              <a class="text-link" href="${c.codePath}">${escapeHtml(c.codeLabel)} ${svgIcon('up')}</a>
              <a class="text-link" data-files="${c.key}" href="/models/${c.downloadFile}" download="${c.downloadName}" aria-label="${escapeHtml(c.downloadAria)}">${escapeHtml(c.downloadLabel)} ${svgIcon('down')}</a>
            </div>
          </article>`).concat([
    ['saltline', 'Saltline', 'Seaside town', 'Two fighters in a sunlit street that runs down to a harbour',
      'Walk, run and spar through a hillside town above a working harbour.', 'Play', 600],
    ...(workshops ? [['dove', 'Dove Wash', 'Desert road', 'A concrete culvert beside a red dirt bank with Joshua trees',
      'Ride across the steel truss or explore the wash on foot.', 'Ride', 450]] : []),
  ].map(([key, title, type, alt, caption, action, height]) => `<article class="entry">
            <a href="/${key}/">
              <div class="picture">
                <img src="/stills/${key}-800.webp" alt="${alt}" width="800" height="${height}" loading="lazy">
                <span class="chip">${type}</span>
              </div>
              <h3>${title} ${svgIcon('up')}</h3>
            </a>
            <p>${caption}</p>
            <p class="license-note">CC0-1.0 art · Apache-2.0 code</p>
            <div class="entry-meta">
              <a class="text-link" href="/${key}/">${action} ${svgIcon('arrow')}</a>
              <a class="text-link" href="/code/${key}/">Code ${svgIcon('up')}</a>
            </div>
          </article>`)).join('\n          ')

  const staticGames = GAMES.map(g => `<article class="game">
            <div class="picture">
              <img src="/stills/game-${g.still}-800.webp" srcset="/stills/game-${g.still}-800.webp 800w, /stills/game-${g.still}-1600.webp 1600w" sizes="(max-width: 760px) 91vw, 45vw" alt="${escapeHtml(g.alt)}" width="1600" height="900" loading="lazy">
              <span class="chip">${escapeHtml(g.engine)}</span>
            </div>
            <h3>${escapeHtml(g.title)}</h3>
            <p>${escapeHtml(g.made)}</p>
            ${g.url
              ? `<a class="text-link" href="${g.url}" target="_blank" rel="noopener noreferrer">${escapeHtml(g.link)} ${svgIcon('up')}</a>`
              : `<span class="mono">${escapeHtml(g.status ?? 'In development')}</span>`}
          </article>`).join('\n          ')

  const docLink = (doc, label) =>
    `<a class="text-link" href="${REPO_BLOB}docs/${doc}" target="_blank" rel="noopener noreferrer">${escapeHtml(label)} ${svgIcon('up')}</a>`
  const staticNews = NEWS.items.map(n => `<article class="new">
            <h3>${escapeHtml(n.title)}</h3>
            <p>${escapeHtml(n.text)}</p>
            <div class="actions">${n.page
              ? `<a class="text-link" href="${n.page}">${escapeHtml(n.link)} ${svgIcon('arrow')}</a>`
              : docLink(n.doc, 'Read the guide')}${n.experimental ? '<span class="mono">Experimental</span>' : ''}</div>
          </article>`).join('\n          ')
  const staticNewsBefore = `${escapeHtml(NEWS.before.text)} ${docLink(NEWS.before.doc, NEWS.before.link).replace('text-link', 'inline-link').replace(/ <svg.*<\/svg>/s, '')}.`

  const staticComparison = `${formatNumber(models.sparse.triangles)} triangles (3 arches, ${formatMb(models.sparse.bytes)}) vs ${formatNumber(models.aurelian.triangles)} triangles (6 arches, ${formatMb(models.aurelian.bytes)}) · ${models.aurelian.primitives} mesh primitives. Both builds come from aurelian.gw.py.`

  const staticDestinations = PLATFORM_MATRIX.map((row, idx) =>
    `<button type="button" aria-pressed="${idx === 0 ? 'true' : 'false'}">${escapeHtml(row.target.replace(' (Chrome / Chromium)', ''))}</button>`
  ).join('')

  const staticHandover = `<div class="mono">three.js &nbsp; / &nbsp; Revision check</div>
            <h3>Replace a model in a running scene.</h3>
            <p>Load the revision with the previous instance. Keep your placed model attached while the helper checks the replacement. Swap only after the new one is ready.</p>
            <div class="test">${svgIcon('check')}<span>Try a missing texture first. The placed instance should still be on screen.</span></div>`

  const staticSetup = [
    ['1. Create a virtual environment (Windows · PowerShell 7)', 'py -3.13 -m venv .venv && . ./.venv/Scripts/Activate.ps1'],
    ['1b. Or on macOS (zsh) / Linux (bash)', 'python3.13 -m venv .venv && source .venv/bin/activate'],
    [released ? '2. Install Greenware' : '2. Install the supplied portable wheel', installCommand(released)],
    ['3. Check the tools and your devices', 'greenware discover --capabilities'],
    ['4. Make a workspace. For an agent, choose its client with --harness', 'greenware init --path my-models --skills'],
    ['5. Copy Aurelian into it', 'greenware examples --copy example:aurelian --out my-models/programs'],
    ['6. Build it, then open my-models/out/aurelian', 'greenware build --program my-models/programs/aurelian/aurelian.gw.py --out my-models/out'],
  ].map(([label, cmd]) => `<p>${escapeHtml(label)}</p><code>${escapeHtml(cmd)}</code>`).join('')

  const staticHeroCounter = '01 / 0' + (3 + Number(figure) + Number(workshops))
  const staticClosingLicense =
    'The core and Python examples use <strong>Apache-2.0</strong>. The optional Blender add-on uses GPL-3.0-or-later. The five original showcase GLBs (Aurelian 6-arch and 3-arch, Meridian Anchorage, Gallery of Tides and The Pump Vault environment), Dove Wash, and the Saltline town and characters are <strong>CC0-1.0</strong>. ' +
    (figure
      ? 'Bane is fan art of a third-party character, not affiliated with or endorsed by its owner, and is excluded from both licenses. '
      : 'Brand marks including the Sprout logo, supplied references and presentation films and audio stay outside CC0-1.0. ') +
    `Contributions are welcome on Windows, macOS and Linux via <a class="inline-link" href="${CONTRIBUTE_URL}" target="_blank" rel="noopener noreferrer">CONTRIBUTING.md</a>${released ? '' : ' (private preview access)'}.`

  return html
    .replace('<!--INSTALL_STATUS-->', released ? 'Open source' : 'Local preview')
    .replace('<!--INSTALL_NOTE-->', released
      ? `Install Greenware ${version} from PyPI. The native renderer works without Blender or a game engine.`
      : 'Greenware is in private preview. These steps use a supplied wheel. The public package name is reserved.')
    .replace('<!--HEAD_SEO-->', headInject)
    .replace('<!--STATIC_HERO_COUNTER-->', staticHeroCounter)
    .replace('<!--STATIC_CARDS-->', staticCards)
    .replace('<!--STATIC_GAMES-->', staticGames)
    .replace('<!--NEWS_VERSION-->', NEWS.version)
    .replace('<!--STATIC_NEWS-->', staticNews)
    .replace('<!--STATIC_NEWS_BEFORE-->', staticNewsBefore)
    .replace('<!--STATIC_COMPARISON-->', escapeHtml(staticComparison))
    .replace('<!--STATIC_DESTINATIONS-->', staticDestinations)
    .replace('<!--STATIC_HANDOVER-->', staticHandover)
    .replace('<!--STATIC_CLOSING_LICENSE-->', staticClosingLicense)
    .replace('<!--STATIC_SETUP-->', staticSetup)
    .replace(/<i data-icon="([a-z]+)"><\/i>/g, (_, name) => svgIcon(name))
}

export function generateStaticAssets({ released = false, indexable, figure = true, workshops = withDove(), cssFiles, jsFile, siteRoot = SITE_ROOT, examplesRoot = EXAMPLES_ROOT }) {
  const index = shownExamples(readExampleIndex(examplesRoot), figure)
  const models = readModelData(siteRoot)
  const walkthroughs = loadWalkthroughs({ examplesRoot, siteRoot, figure, workshops })

  const files = new Map()
  const docs = guide({ released, indexable, cssFiles, jsFile })
  files.set('docs/index.html', docs.html)
  files.set('docs.md', docs.markdown)
  files.set('code/index.html', renderCodeIndexHtml({ released, walkthroughs, index, indexable, figure, cssFiles, jsFile }))
  files.set('code.md', renderCodeIndexMarkdown({ released, walkthroughs, index, figure }))
  for (const w of walkthroughs) {
    files.set(`code/${w.slug}/index.html`, renderWalkthroughHtml({ released, walkthrough: w, allWalkthroughs: walkthroughs, indexable, figure, cssFiles, jsFile }))
    files.set(`code/${w.slug}.md`, renderWalkthroughMarkdown({ released, walkthrough: w, figure }))
  }
  files.set('404.html', render404Html({ walkthroughs, exampleCount: index.examples.length, indexable, cssFiles, jsFile }))
  files.set('robots.txt', buildRobotsTxt({ indexable }))
  files.set('sitemap.xml', buildSitemapXml(walkthroughs, workshops))
  files.set('llms.txt', buildLlmsTxt({ released, walkthroughs, index, figure }))
  files.set('examples-index.v1.json', buildExamplesIndexJson({ released, walkthroughs, index, models, figure }))

  return { files, walkthroughs, index, allowlist: ALLOWLIST }
}
