import tides from './data/tides.model.json'
import aurelian from './data/aurelian.model.json'
import dock from './data/dock.model.json'
import figure from './data/figure.model.json'
import vault from './data/vault.model.json'

declare const __FIGURE__: boolean

export const BANE_FANART_NOTICE = __FIGURE__
  ? 'Fan art of a third-party character, not affiliated with or endorsed by its owner. Excluded from CC0-1.0 and Apache-2.0.'
  : ''

export type Model = {
  file: string
  sha256?: string
  bytes: number
  triangles: number
  primitives: number
  joints: number
  clips: string[]
  textures: number
}

export type Work = {
  title: string
  type: string
  action: string
  place: string
  alt: string
  asset: Model
  environment: Model | undefined
  subject: string
  detail: string
  caption: string
  entry: string
  close: string
  exterior: string
  codePath: string
  codeLabel: string
  licenseLabel: string
  fanArt: boolean
  buttons: readonly (readonly [string, string])[]
  axis: string
  aim: string
  tip: string
}

export type Key = 'tides' | 'aurelian' | 'bane'

const tidesWork: Work = {
  title: 'Gallery of Tides', type: 'Architecture', action: 'Walk', place: 'The observatory',
  alt: 'Two carved lions and an armillary sphere inside a vaulted marble gallery',
  asset: tides, environment: undefined, subject: 'The solar clock', detail: 'clock',
  caption: 'Climb the steps to the brass sun. Follow the colonnade outside to the quay.',
  entry: 'example:gallery/tides', close: 'Celestial rings', exterior: 'South approach',
  codePath: '/code/gallery/', codeLabel: 'Code',
  licenseLabel: 'CC0-1.0 art · Apache-2.0 code', fanArt: false,
  buttons: [['ShiftLeft', 'Sprint']], axis: 'Walk', aim: 'Drag to look',
  tip: 'Walk between the lions or head back through the arch to reach the sea.',
}

const aurelianWork: Work = {
  title: 'Aurelian', type: 'Spacecraft', action: 'Fly', place: 'Meridian Station',
  alt: 'An ivory ship with an open ribbed hull high above a blue planet',
  asset: aurelian, environment: dock, subject: 'Aurelian', detail: 'aurelian',
  caption: 'Follow the gold ribs from the 1.87 km hull to the spires above the engines.',
  entry: 'example:aurelian', close: 'The crown', exterior: 'Meridian Station',
  codePath: '/code/aurelian/', codeLabel: 'Code',
  licenseLabel: 'CC0-1.0 art · Apache-2.0 code', fanArt: false,
  buttons: [['ShiftLeft', 'Boost'], ['KeyQ', 'Dive'], ['KeyE', 'Climb'], ['Space', 'Pulse'], ['KeyC', 'Bridge']],
  axis: 'Thrust, brake and turn', aim: 'Drag to steer',
  tip: 'Hold W to clear the berth, then boost through the blue rings. Switch views with C.',
}

export const works = (__FIGURE__
  ? {
      tides: tidesWork,
      aurelian: aurelianWork,
      bane: {
        title: 'Bane', type: 'Character · Fan art', action: 'Play', place: 'The pump vault',
        alt: 'A masked character in worn olive canvas beneath the warm lamps of a pump vault',
        asset: figure, environment: vault, subject: 'Bane', detail: 'bane',
        caption: 'Inspect the mask and rig, then take control on the wet floor of the pump vault.',
        entry: 'example:pumpvault', close: 'Mask', exterior: 'Open arms',
        codePath: '/code/pumpvault/', codeLabel: 'Vault code',
        licenseLabel: 'Fan art · Excluded from CC0 & Apache-2.0 (vault CC0-1.0)', fanArt: true,
        buttons: [['ShiftLeft', 'Run'], ['Space', 'Jump'], ['KeyJ', 'Strike'], ['KeyK', 'Slam'],
          ['KeyC', 'Crouch'], ['KeyG', 'Guard'], ['KeyT', 'Challenge']],
        axis: 'Move', aim: 'Drag to look',
        tip: 'Move away from the spillway. Try a running jump or hold G for a guard.',
      } satisfies Work,
    }
  : { tides: tidesWork, aurelian: aurelianWork }) as Record<Key, Work>

export const ids: Key[] = __FIGURE__ ? ['aurelian', 'bane', 'tides'] : ['aurelian', 'tides']
export const number = (n: number) => n.toLocaleString('en-US')
export const mb = (n: number) => (n / 1e6).toFixed(2) + ' MB'
export const shotURL = (key: Key, mode = 'inspect', shot = '') =>
  '#view/' + key + '/' + mode + (shot ? '/' + encodeURIComponent(shot) : '')
