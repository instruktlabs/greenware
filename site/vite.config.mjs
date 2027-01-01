import { createHash } from 'node:crypto'
import { existsSync, readFileSync } from 'node:fs'
import { fileURLToPath } from 'node:url'
import { defineConfig } from 'vite'
import { gzipModel } from './scripts/transfer.mjs'
import { shownExamples } from './scripts/excerpts.mjs'
import { variant, released } from './scripts/variant.mjs'
import { enrichHomeHtml, enrichPageHtml, generateStaticAssets, waiting } from './scripts/site-pages.mjs'

import { checkedWorkshops, offered, workshopMode } from './scripts/workshops.mjs'
const workshops = workshopMode()
const localStudies = process.env.GREENWARE_LOCAL_STUDIES === '1'
const mode = { ...variant(), released: released(), workshops }
if(localStudies && (mode.indexable || mode.released)) throw Error('Studies require a private preview')
const read = name => readFileSync(fileURLToPath(new URL(name, import.meta.url)))
const filmPath = new URL('.local/film.json', import.meta.url)
const film = mode.figure && existsSync(filmPath) ? JSON.parse(readFileSync(filmPath, 'utf8')) : null
const footage = []
function reviewed(reel, aspect) {
  const { file, sha256, frames } = reel
  if (!/^[a-f0-9]{64}$/.test(sha256) || file !== 'greenware-' + aspect + '-' + sha256.slice(0, 12) + '.mp4' ||
      !Number.isSafeInteger(frames) || frames <= 0 || frames !== film.landscape.frames)
    throw Error('Invalid staging record for ' + aspect + ' film')
  const data = read('public/film/' + file)
  if (createHash('sha256').update(data).digest('hex') !== sha256)
    throw Error('Staged film changed ' + file)
  footage.push(['film/' + file, data])
  return file
}
const reel = film && {
  landscape: reviewed(film.landscape, 'wide'),
  portrait: reviewed(film.portrait, 'tall'),
  seconds: film.landscape.frames / 24,
}
const models = ['tides', 'aurelian', 'sparse', 'dock', 'vault', 'saltline', 'redline', 'afterglow', ...(workshops ? ['wash', 'runoff'] : []), ...(mode.figure ? ['figure'] : [])]
const covers = [
  'tides-800', 'tides-1600', 'tides-2304', 'aurelian-800', 'aurelian-1600',
  ...(mode.figure ? ['bane-800', 'bane-1600'] : []),
  'clock-960', 'pump-960', 'gate-960', 'port-960', 'saltline-800', 'saltline-1600',
  'dove-800', 'dove-1600',
  ...['ski-sim-800', 'ski-sim-1600', 'rough-house-800', 'rough-house-1600', 'objekt-62-800', 'objekt-62-1600', 'sperm-whale-800', 'sperm-whale-1600',
    'plow-empire-800', 'plow-empire-1600', 'mongu-world-800', 'mongu-world-1600'].map(n => 'game-' + n),
]

function collectEntryCss(bundle, entryChunk) {
  const seen = new Set()
  const css = []
  function visit(chunk) {
    if (!chunk || chunk.type !== 'chunk' || seen.has(chunk.fileName)) return
    seen.add(chunk.fileName)
    for (const dep of chunk.imports ?? []) visit(bundle[dep])
    for (const sheet of chunk.viteMetadata?.importedCss ?? []) {
      const href = '/' + sheet
      if (!css.includes(href)) css.push(href)
    }
  }
  visit(entryChunk)
  return css
}

function buildHeaders(indexable) {
  const globalHeaders = [
    '  Referrer-Policy: strict-origin-when-cross-origin',
    '  X-Content-Type-Options: nosniff',
    '  Permissions-Policy: microphone=(), camera=(), geolocation=()',
    ...(indexable ? [] : ['  X-Robots-Tag: noindex, nofollow']),
  ]
  return [
    '/models/*',
    '  Cache-Control: public, max-age=31536000, immutable',
    '/assets/*',
    '  Cache-Control: public, max-age=31536000, immutable',
    '/film/*',
    '  Cache-Control: public, max-age=31536000, immutable',
    '/stills/*',
    '  Cache-Control: public, max-age=0, must-revalidate',
    '/*',
    ...globalHeaders,
    '',
  ].join('\n')
}

// Staging retains earlier builds for comparisons. Emit only the approved files.
// No recipes, reference images or prior versions leave staging.
export default defineConfig({
  define: {
    __RELEASED__: JSON.stringify(mode.released),
    __WAITING__: JSON.stringify(waiting.filter(name => mode.figure || name !== 'bane')),
    __FILM__: JSON.stringify(reel),
    __STUDIES__: JSON.stringify(localStudies || workshops),
    __WORKSHOPS_URL__: JSON.stringify(workshops ? '/library/workshops.json' : '/library/studies.json'),
    __FIGURE__: JSON.stringify(mode.figure),
  },
  // The crowd page shares its drawing code with tools/crowd. That code must use this folder's three.js, and only one.
  resolve: { dedupe: ['three'] },
  server: { host: '127.0.0.1' },
  preview: { host: '127.0.0.1' },
  build: {
    outDir: process.env.GREENWARE_SITE_BUILD ?? 'build',
    emptyOutDir: true,
    copyPublicDir: false,
    sourcemap: false,
    assetsInlineLimit: 0,
    rolldownOptions: {
      input: {
        index: 'index.html',
        ...(localStudies || workshops ? { dove: 'dove/index.html' } : {}),
        saltline: 'saltline/index.html',
        crowd: 'crowd/index.html',
        explorer: 'examples/index.html',
        gallery: 'gallery/index.html',
        code: 'src/code.ts',
      },
      // Both renderers use this. In a file of its own, it never joins our code.
      output: { codeSplitting: { groups: [{ name: 'three.core', test: /three[\\/]build[\\/]three\.core\.js$/ }] } },
    },
  },
  plugins: [
    {
      name: 'greenware-catalog',
      enforce: 'pre',
      transform(code, id) {
        if (id.split('?')[0].endsWith('/examples/index.json'))
          return { code: JSON.stringify(shownExamples(JSON.parse(code), mode.figure)), map: null }
      },
    },
    {
      name: 'greenware-pages',
      transformIndexHtml(html, ctx) {
        const page = /^\/(examples|gallery|saltline|crowd|dove)\//.exec(ctx.path)?.[1]
        if (page) return enrichPageHtml(html, page, mode)
        return enrichHomeHtml(html, mode)
      },
      configureServer(server) {
        server.middlewares.use((req, res, next) => {
          const clean = (req.url || '/').split('?')[0]
          const { files } = generateStaticAssets({
            released: mode.released, indexable: mode.indexable,
            figure: mode.figure, workshops,
            cssFiles: ['/src/base.css', '/src/code.css'],
            jsFile: '/src/code.ts',
          })
          if (!clean.endsWith('/') && files.has(clean.slice(1) + '/index.html')) {
            res.statusCode = 301
            res.setHeader('Location', clean + '/')
            res.end()
            return
          }
          const key = clean.endsWith('/') ? clean.slice(1) + 'index.html' : clean.slice(1)
          if (!files.has(key)) return next()
          const body = files.get(key)
          const type = key.endsWith('.html') ? 'text/html; charset=utf-8'
            : key.endsWith('.json') ? 'application/json; charset=utf-8'
            : key.endsWith('.xml') ? 'application/xml; charset=utf-8'
            : key.endsWith('.md') ? 'text/markdown; charset=utf-8'
            : 'text/plain; charset=utf-8'
          res.setHeader('Content-Type', type)
          res.end(body)
        })
      },
    },
    {
      name: 'greenware-delivery',
      apply: 'build',
      generateBundle(_, bundle) {
        const emit = (fileName, source) => {
          const size = typeof source === 'string' ? Buffer.byteLength(source) : source.length
          if (!size || size >= 25 * 1024 * 1024) throw Error('Unexpected file size ' + fileName)
          this.emitFile({ type: 'asset', fileName, source })
        }

        const codeChunk = Object.values(bundle).find(
          item => item.type === 'chunk' && item.isEntry && item.name === 'code',
        )
        if (!codeChunk) throw Error('Missing built entry chunk for code gallery')
        const codeCss = collectEntryCss(bundle, codeChunk)
        if (!codeCss.length) throw Error('Missing built stylesheet for code gallery')

        const { files: staticFiles } = generateStaticAssets({
          released: mode.released, indexable: mode.indexable,
          figure: mode.figure, workshops,
          cssFiles: codeCss,
          jsFile: '/' + codeChunk.fileName,
        })
        for (const [fileName, content] of staticFiles) emit(fileName, content)

        for (const [path, data] of footage) emit(path, data)
        for (const key of models) {
          const desc = JSON.parse(read('src/data/' + key + '.model.json'))
          const { file, bytes, sha256 } = desc
          if (!/^[a-f0-9]{64}$/.test(sha256) || file !== key + '-' + sha256.slice(0, 12) + '.glb')
            throw Error('Review the staged filename and hash for ' + key)
          const data = read('public/models/' + file)
          if (data.length !== bytes || createHash('sha256').update(data).digest('hex') !== sha256)
            throw Error('Staged file changed ' + file)
          emit('models/' + file, data)
          emit('models/' + file + '.gz', gzipModel(data))
        }
        for (const [kind, { file, bytes, sha256 }] of Object.entries(JSON.parse(read('src/data/crowd.json')))) {
          if (!/^[a-f0-9]{64}$/.test(sha256) || file !== 'crowd-' + sha256.slice(0, 12) + (kind === 'people' ? '.glb' : '.json'))
            throw Error('Review the staged filename and hash for the crowd')
          const data = read('public/models/' + file)
          if (data.length !== bytes || createHash('sha256').update(data).digest('hex') !== sha256)
            throw Error('Staged file changed ' + file)
          emit('models/' + file, data)
          if (kind === 'people') emit('models/' + file + '.gz', gzipModel(data))
        }
        const allowed = [
          'identity/sprout.webp', 'identity/sprout.svg', 'identity/notices.txt',
          'stills/greenware-social.jpg',
          ...covers.map(n => 'stills/' + n + '.webp'),
        ]
        for (const path of allowed) emit(path, read('public/' + path))
        const media = new Set()
        const entries = JSON.parse(read('public/library/index.json'))
        const sources = JSON.parse(read('public/library/sources.json'))
        if (!mode.figure) {
          delete entries['example:bane']
          for (const path of Object.keys(sources)) if (path.startsWith('bane/')) delete sources[path]
        }
        emit('library/index.json', JSON.stringify(entries, null, 2) + '\n')
        emit('library/sources.json', JSON.stringify(sources))
        if (workshops) {
          const reviewed = offered(checkedWorkshops(path=>read('public/'+path)))
          Object.assign(entries,reviewed.media)
          emit('library/workshops.json',reviewed.manifest)
        }
        if (localStudies) {
          const studies = read('public/library/studies.json')
          Object.assign(entries, JSON.parse(studies).media)
          emit('library/studies.json', studies)
        }
        for (const { model, poster } of Object.values(entries)) {
          for (const url of [model, poster].flat()) {
            if (url.startsWith('/models/')) continue
            if (!/^\/library\/[a-f0-9]{20}\.(glb|jpg|bin)$/.test(url)) throw Error('Invalid example media path')
            media.add(url.slice(1))
          }
        }
        for (const path of media) {
          const data = read('public/' + path)
          const key = createHash('sha256').update(data).digest('hex').slice(0, 20)
          if (!path.startsWith('library/' + key + '.')) throw Error('Changed example media ' + path)
          emit(path, data)
        }
        emit('_headers', buildHeaders(mode.indexable))
      },
    },
  ],
})
