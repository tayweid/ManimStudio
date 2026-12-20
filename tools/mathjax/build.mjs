import {build} from 'esbuild'

await build({
  entryPoints: ['entry.mjs'],
  outfile: '../../manimstudio/fonts/mathjax/tex-svg.js',
  bundle: true,
  minify: true,
  // Select the TeX outlines at build time so the NewCM defaults stay out.
  alias: {'#default-font': '@mathjax/mathjax-tex-font/mjs'},
  // Evaluating the file returns the renderer, even in a page with its own MathJax.
  format: 'iife',
  globalName: 'renderer',
  banner: {js: '(() => { /* MathJax TeX SVG bundle. See NOTICE.txt and LICENSE.txt. */'},
  footer: {js: 'return renderer.default\n})()'},
})
