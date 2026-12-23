// The build switches. Both are read once, here, by the build, the credits and the tests.
//
//   GREENWARE_SITE_INDEX=1   the indexable production variant. Unset: private preview,
//                            every page says noindex and robots.txt disallows everything.
//   GREENWARE_SITE_FIGURE=0  leave the character out: no figure model, stills, viewer,
//                            library picture or credit. Unset: the character is included.
//
// Any other value stops the build, so a typo can never publish an indexable preview.
export const ORIGIN = 'https://greenware.dev'

function flag(name, fallback, env) {
  const value = env[name]
  if (value === undefined || value === '') return fallback
  if (value !== '0' && value !== '1') throw Error(`${name} must be 0 or 1, not ${JSON.stringify(value)}`)
  return value === '1'
}

/** @returns {{indexable: boolean, figure: boolean}} */
export function variant(env = process.env) {
  return {
    indexable: flag('GREENWARE_SITE_INDEX', false, env),
    figure: flag('GREENWARE_SITE_FIGURE', true, env),
  }
}

// Workshops added since the version on PyPI. A released site must not offer to copy them with
// `pip install greenware`. Raising the package version ends this by itself.
const added = { since: '0.1.5', workshops: ['saltline', 'dove', 'bane'] }

/** @returns {string[]} the workshops that a visitor's installed package does not have yet */
export function unreleased(version, env = process.env) {
  return released(env) && version === added.since ? added.workshops : []
}

// Independent of indexing. A launch rehearsal must still be able to say noindex.
export function released(env = process.env) {
  return flag('GREENWARE_SITE_RELEASED', false, env)
}
