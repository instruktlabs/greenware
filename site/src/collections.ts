/** The examples page lists every example. The gallery is its polished part: these workshops,
 * each the scene and assets of one of the site's five scenes. */
export const polished = ['aurelian', 'berth', 'gallery', 'pumpvault', 'saltline', 'dove']

/** Scenes with a page of their own. The others open in the home page's viewer. */
export const pages = ['saltline', 'dove', 'crowd']
export const play = (key: string) => pages.includes(key) ? '/' + key + '/' : '/#view/' + key + '/play'
