// Refresh when staging the covers and before each production build.
import { execFileSync } from 'node:child_process'
import { mkdir, readFile, writeFile } from 'node:fs/promises'
import { variant } from './variant.mjs'

const { figure } = variant()
const files = ['instrument-sans', 'newsreader', 'ibm-plex-mono']
const notices = await Promise.all(files.map(async name => {
  const folder = name === 'ibm-plex-mono' ? '@fontsource' : '@fontsource-variable'
  return name + '\n' + await readFile('node_modules/' + folder + '/' + name + '/LICENSE', 'utf8')
}))
notices.push('Three.js\n' + await readFile('node_modules/three/LICENSE', 'utf8'))
const core = await readFile('node_modules/three/build/three.core.js', 'utf8')
const earcut = await readFile('../importers/greenware-three/THIRD_PARTY_NOTICES.txt', 'utf8')
if (!core.includes('mapbox/earcut/tree/v3.0.2') || !earcut.includes('Copyright (c) 2024, Mapbox'))
  throw Error('Review the Earcut version and notice in Three.js before staging the site.')
notices.push('Mapbox Earcut\n' + earcut)
// The Three.js distribution includes the meshoptimizer decoder as a separate work.
const decoder = await readFile('node_modules/three/examples/jsm/libs/meshopt_decoder.module.js', 'utf8')
const license = execFileSync('tar', ['-xOf', '../src/greenware/levels/meshoptimizer-1.1.1.tgz', 'package/LICENSE.md'], { encoding: 'utf8' })
if (!/Built from meshoptimizer 1\.3(?:\.\d+)?\s/.test(decoder) ||
    !license.includes('2016-2026 Arseny Kapoulkine') || !license.includes('MIT License'))
  throw Error('Review the meshoptimizer notice for this decoder before staging the site.')
notices.push('Meshoptimizer decoder\n' + license)

const siteLicense = [
  'Greenware licensing and attribution (Instrukt Labs)',
  'Optional Blender add-on: GPL-3.0-or-later.',
  'Core software and original Python examples: Apache License, Version 2.0 (https://www.apache.org/licenses/LICENSE-2.0).',
  'Original showcase art (Aurelian six-arch, Aurelian three-arch, Meridian Anchorage, Gallery of Tides, The Pump Vault environment, Dove Wash with its Kestrel motorcycle, and the Saltline town with its characters Redline and Afterglow) and the models of the Aurora Pass, Frostwater, Ridge Lake, Pipit, Walking surveyor, Trail stop bench and Solid edges examples: CC0 1.0 Universal (https://creativecommons.org/publicdomain/zero/1.0/).',
  ...(figure
    ? [
        'Exclusions: Bane is fan art of a third-party character, not affiliated with or endorsed by its owner, and is explicitly excluded from CC0-1.0 and Apache-2.0.',
      ]
    : []),
  'Brand marks including the Sprout logo and the cast emblem example, supplied references and presentation films and audio are also excluded from CC0-1.0.',
].join('\n')
notices.push(siteLicense)

await mkdir('public/identity', { recursive: true })
await writeFile('public/identity/notices.txt', notices.join('\n\n') + '\n')
