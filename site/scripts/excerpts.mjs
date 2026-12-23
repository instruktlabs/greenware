// Build-time source extractor and deterministic Python highlighter.
// Only files explicitly listed in ALLOWLIST and in ../examples/index.json may be read.
// Every excerpt is verified against line bounds, edge lines and required anchors so
// source edits cannot silently drift out of sync with the walkthrough pages.
import { createHash } from 'node:crypto'
import { lstatSync, readFileSync } from 'node:fs'
import path from 'node:path'
import { fileURLToPath } from 'node:url'

export const SITE_ROOT = fileURLToPath(new URL('..', import.meta.url))
export const EXAMPLES_ROOT = path.resolve(SITE_ROOT, '..', 'examples')

export const ALLOWLIST = Object.freeze([
  'aurelian/aurelian.gw.py',
  'aurelian/city.py',
  'aurelian/corona.py',
  'aurelian/enamel.py',
  'aurelian/hull.py',
  'aurelian/shipyard.py',
  'aurelian/signals.py',
  'aurelian/transoms.py',
  'berth/berth.scene.gw.py',
  'berth/channel.py',
  'berth/contact.py',
  'berth/crossing.gw.py',
  'berth/inspection.py',
  'berth/pilot.gw.py',
  'berth/port.gw.py',
  'berth/pressworks.py',
  'berth/relay.gw.py',
  'berth/saddle.gw.py',
  'berth/shipcoat.py',
  'berth/spine.gw.py',
  'berth/terminal.py',
  'berth/viaduct.gw.py',
  'dove/bajada.gw.py',
  'dove/culvert.gw.py',
  'dove/dove.scene.gw.py',
  'dove/joshua.gw.py',
  'dove/kestrel.gw.py',
  'dove/scrub.gw.py',
  'dove/trestle.gw.py',
  'dove/wash_land.py',
  'dove/wash_paving.py',
  'dove/wash_plants.py',
  'dove/wash_rock.py',
  'dove/wash_surfaces.py',
  'gallery/arcade.gw.py',
  'gallery/armillary.gw.py',
  'gallery/atelier.py',
  'gallery/audit.py',
  'gallery/basin.gw.py',
  'gallery/bays.py',
  'gallery/belvedere.gw.py',
  'gallery/buttress.gw.py',
  'gallery/canvases.gw.py',
  'gallery/chart.py',
  'gallery/dais.gw.py',
  'gallery/dial.py',
  'gallery/entrance.gw.py',
  'gallery/glazes.py',
  'gallery/griffin.gw.py',
  'gallery/landing.gw.py',
  'gallery/lion.gw.py',
  'gallery/mooring.gw.py',
  'gallery/navigation.py',
  'gallery/oils.py',
  'gallery/order.gw.py',
  'gallery/pavilion.gw.py',
  'gallery/portico.gw.py',
  'gallery/rail.gw.py',
  'gallery/rib.gw.py',
  'gallery/statuary.py',
  'gallery/survey.py',
  'gallery/tides.py',
  'gallery/tides.scene.gw.py',
  'gallery/twinports.py',
  'gallery/vault.gw.py',
  'pumpvault/audit.py',
  'pumpvault/bridge.gw.py',
  'pumpvault/bulkhead.gw.py',
  'pumpvault/causeway.gw.py',
  'pumpvault/crown.gw.py',
  'pumpvault/finishes.py',
  'pumpvault/gallery.gw.py',
  'pumpvault/header.gw.py',
  'pumpvault/lantern.gw.py',
  'pumpvault/machinery.py',
  'pumpvault/masonry.py',
  'pumpvault/navigation.py',
  'pumpvault/outlet.gw.py',
  'pumpvault/pump.gw.py',
  'pumpvault/pumpvault.scene.gw.py',
  'pumpvault/rib.gw.py',
  'pumpvault/survey.py',
  'pumpvault/vault.gw.py',
  'pumpvault/workshop.py',
  'saltline/afterglow.gw.py',
  'saltline/afterglow_clothing.py',
  'saltline/agave.gw.py',
  'saltline/arch.py',
  'saltline/barista.gw.py',
  'saltline/bridge.gw.py',
  'saltline/cafe.gw.py',
  'saltline/cafe_table.gw.py',
  'saltline/clearance.py',
  'saltline/container.gw.py',
  'saltline/costume.py',
  'saltline/coupe.gw.py',
  'saltline/crane.gw.py',
  'saltline/daffodils.gw.py',
  'saltline/distance.py',
  'saltline/eyes.py',
  'saltline/figure.py',
  'saltline/figures.py',
  'saltline/flora.py',
  'saltline/flowers.gw.py',
  'saltline/freighter.gw.py',
  'saltline/hair.py',
  'saltline/hand.py',
  'saltline/harbor_block.gw.py',
  'saltline/head.py',
  'saltline/headform.py',
  'saltline/kerb_pine.gw.py',
  'saltline/kit.py',
  'saltline/lamp.gw.py',
  'saltline/launch.gw.py',
  'saltline/layout.py',
  'saltline/maritime.py',
  'saltline/marks.py',
  'saltline/motoring.py',
  'saltline/opposition.py',
  'saltline/outfits.py',
  'saltline/pack.py',
  'saltline/palette.py',
  'saltline/pedestrian.gw.py',
  'saltline/pine.gw.py',
  'saltline/planter_box.gw.py',
  'saltline/planter_wall.gw.py',
  'saltline/pontoon.gw.py',
  'saltline/quay.gw.py',
  'saltline/redline.gw.py',
  'saltline/redline_clothing.py',
  'saltline/refit.py',
  'saltline/relief.py',
  'saltline/roof_shade.gw.py',
  'saltline/saltline.scene.gw.py',
  'saltline/sculpt.py',
  'saltline/skyline.gw.py',
  'saltline/sloop.gw.py',
  'saltline/stair.gw.py',
  'saltline/street.gw.py',
  'saltline/street_pine.gw.py',
  'saltline/textures.py',
  'saltline/townhouse.gw.py',
  'saltline/trousers.py',
  'saltline/truck.gw.py',
  'saltline/upper_house.gw.py',
  'saltline/wardrobe.py',
  'saltline/warehouse.gw.py',
  'saltline/wires.gw.py',
])

const ALLOWED_SET = new Set(ALLOWLIST)

export function readExampleIndex(examplesRoot = EXAMPLES_ROOT) {
  return JSON.parse(readFileSync(path.join(examplesRoot, 'index.json'), 'utf8'))
}

/** The catalog a build shows. Without the character, his example goes too. */
export function shownExamples(index, figure = true) {
  if (figure) return index
  const { bane, ...workshops } = index.workshops
  return { ...index, workshops, examples: index.examples.filter(e => e.id !== 'example:bane') }
}

function assertInWorkshops(relPath, index) {
  const parts = relPath.split('/')
  if (parts.length !== 2) throw Error(`Allowlisted path must be <workshop>/<file>: ${relPath}`)
  const [workshop, file] = parts
  const files = index.workshops?.[workshop]
  if (!Array.isArray(files) || !files.includes(file)) {
    throw Error(`Allowlisted source file is missing from examples/index.json: ${relPath}`)
  }
}

export function resolveAllowedExample(relPath, examplesRoot = EXAMPLES_ROOT, index = readExampleIndex(examplesRoot)) {
  if (!ALLOWED_SET.has(relPath)) {
    throw Error(`Refused to read non-allowlisted source file: ${relPath}`)
  }
  assertInWorkshops(relPath, index)
  const resolved = path.resolve(examplesRoot, relPath)
  const relative = path.relative(examplesRoot, resolved).replaceAll('\\', '/')
  if (relative !== relPath || relative.startsWith('..') || path.isAbsolute(relative)) {
    throw Error(`Path escape rejected for ${relPath}`)
  }
  if (!lstatSync(examplesRoot).isDirectory() || !lstatSync(path.dirname(resolved)).isDirectory()
      || !lstatSync(resolved).isFile()) {
    throw Error(`Expected a regular source file in an unlinked workshop: ${relPath}`)
  }
  return resolved
}

export function escapeHtml(value) {
  return String(value)
    .replaceAll('&', '&amp;')
    .replaceAll('<', '&lt;')
    .replaceAll('>', '&gt;')
    .replaceAll('"', '&quot;')
}

const PY_KEYWORDS = new Set([
  'and', 'as', 'assert', 'async', 'await', 'break', 'class', 'continue', 'def',
  'del', 'elif', 'else', 'except', 'finally', 'for', 'from', 'global', 'if',
  'import', 'in', 'is', 'lambda', 'nonlocal', 'not', 'or', 'pass', 'raise',
  'return', 'try', 'while', 'with', 'yield',
])

const PY_BUILTINS = new Set([
  'True', 'False', 'None', 'abs', 'all', 'any', 'dict', 'enumerate', 'float',
  'int', 'len', 'list', 'map', 'max', 'min', 'next', 'print', 'range', 'round',
  'set', 'sorted', 'str', 'sum', 'tuple', 'zip',
])

// Single-pass tokenizer for single-line Python excerpts (handles docstrings, strings,
// comments, decorators, numbers, keywords, builtins and def/class identifiers).
const PY_TOKEN = /(#.*$)|([fFbBrRuU]{0,2}(?:"""[\s\S]*?"""|'''[\s\S]*?'''|"(?:\\.|[^"\\])*"|'(?:\\.|[^'\\])*'))|(@[A-Za-z_][A-Za-z0-9_.]*)|((?<![A-Za-z0-9_])(?:0[xXbBoO][0-9a-fA-F_]+|\d+\.\d*|\.\d+|\d+)(?:[eE][+-]?\d+)?(?![A-Za-z0-9_]))|(\b[A-Za-z_][A-Za-z0-9_]*\b)/g

export function highlightPythonLine(line) {
  let out = ''
  let lastIndex = 0
  let expectName = false
  for (const match of line.matchAll(PY_TOKEN)) {
    const start = match.index
    if (start > lastIndex) out += escapeHtml(line.slice(lastIndex, start))
    const [raw, comment, str, dec, num, ident] = match
    if (comment) {
      out += `<span class="tok-com">${escapeHtml(comment)}</span>`
      expectName = false
    } else if (str) {
      out += `<span class="tok-str">${escapeHtml(str)}</span>`
      expectName = false
    } else if (dec) {
      out += `<span class="tok-dec">${escapeHtml(dec)}</span>`
      expectName = false
    } else if (num) {
      out += `<span class="tok-num">${escapeHtml(num)}</span>`
      expectName = false
    } else if (ident) {
      if (expectName) {
        out += `<span class="tok-fn">${escapeHtml(ident)}</span>`
        expectName = false
      } else if (PY_KEYWORDS.has(ident)) {
        out += `<span class="tok-kw">${escapeHtml(ident)}</span>`
        expectName = ident === 'def' || ident === 'class'
      } else if (PY_BUILTINS.has(ident)) {
        out += `<span class="tok-bi">${escapeHtml(ident)}</span>`
      } else {
        out += escapeHtml(ident)
      }
    }
    lastIndex = start + raw.length
  }
  if (lastIndex < line.length) out += escapeHtml(line.slice(lastIndex))
  return out
}

export function extractExcerpt(spec, { examplesRoot = EXAMPLES_ROOT, index = readExampleIndex(examplesRoot) } = {}) {
  const { file, start, end, firstLine, lastLine, mustContain = [], highlight = [], annotations = [] } = spec
  const resolved = resolveAllowedExample(file, examplesRoot, index)
  const raw = readFileSync(resolved, 'utf8').replaceAll('\r\n', '\n')
  const allLines = raw.split('\n')
  if (allLines.at(-1) === '') allLines.pop()

  if (!Number.isInteger(start) || !Number.isInteger(end) || start < 1 || end < start || end > allLines.length) {
    throw Error(`Excerpt line range ${file}:L${start}-L${end} is out of bounds (file has ${allLines.length} lines)`)
  }

  const slice = allLines.slice(start - 1, end)
  const actualFirst = slice[0].trim()
  const actualLast = slice.at(-1).trim()
  if (actualFirst !== firstLine) {
    throw Error(`Source drift in ${file}:L${start}: expected ${JSON.stringify(firstLine)}, got ${JSON.stringify(actualFirst)}`)
  }
  if (actualLast !== lastLine) {
    throw Error(`Source drift in ${file}:L${end}: expected ${JSON.stringify(lastLine)}, got ${JSON.stringify(actualLast)}`)
  }

  const text = slice.join('\n')
  for (const needle of mustContain) {
    if (!text.includes(needle)) {
      throw Error(`Source drift in ${file}:L${start}-L${end}: missing expected anchor ${JSON.stringify(needle)}`)
    }
  }

  const hlSet = new Set(highlight)
  for (const lineNo of hlSet) {
    if (!Number.isInteger(lineNo) || lineNo < start || lineNo > end) {
      throw Error(`Highlight line ${lineNo} out of range for ${file}:L${start}-L${end}`)
    }
  }
  for (const note of annotations) {
    const nums = note.range ? note.range : note.lines
    if (!Array.isArray(nums) || !nums.length) {
      throw Error(`Annotation missing lines/range for ${file}:L${start}-L${end}`)
    }
    if (note.range) {
      if (nums.length !== 2 || nums[0] > nums[1]) {
        throw Error(`Invalid annotation range ${JSON.stringify(nums)} for ${file}:L${start}-L${end}`)
      }
    }
    for (const lineNo of nums) {
      if (!Number.isInteger(lineNo) || lineNo < start || lineNo > end) {
        throw Error(`Annotation line ${lineNo} out of range for ${file}:L${start}-L${end}`)
      }
    }
  }

  const sha256 = createHash('sha256').update(text).digest('hex')
  const width = String(end).length
  const htmlLines = slice.map((line, i) => {
    const lineNo = start + i
    const pad = String(lineNo).padStart(width, ' ')
    const cls = hlSet.has(lineNo) ? 'code-line is-hl' : 'code-line'
    return `<span class="${cls}"><span class="ln" aria-hidden="true">${pad}</span><span class="lc">${highlightPythonLine(line)}</span></span>`
  }).join('\n')

  return {
    ...spec,
    text,
    lines: slice,
    sha256,
    html: htmlLines,
    rangeLabel: start === end ? `L${start}` : `L${start}\u2013L${end}`,
    githubAnchor: start === end ? `#L${start}` : `#L${start}-L${end}`,
  }
}
