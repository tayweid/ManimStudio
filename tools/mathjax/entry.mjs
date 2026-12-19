import {mathjax} from '@mathjax/src/mjs/mathjax.js'
import {TeX} from '@mathjax/src/mjs/input/tex.js'
import {SVG} from '@mathjax/src/mjs/output/svg.js'
import {liteAdaptor} from '@mathjax/src/mjs/adaptors/liteAdaptor.js'
import {RegisterHTMLHandler} from '@mathjax/src/mjs/handlers/html.js'
import '@mathjax/src/mjs/input/tex/ams/AmsConfiguration.js'
import '@mathjax/src/mjs/input/tex/color/ColorConfiguration.js'
import '@mathjax/src/mjs/input/tex/boldsymbol/BoldsymbolConfiguration.js'

const adaptor = liteAdaptor()
RegisterHTMLHandler(adaptor)
// Each SVG must contain its glyph paths so that Python can select individual terms.
const svg = new SVG({fontCache: 'none'})

export default function render(source, display = true) {
  // Isolate each formula. tex.reset() alone preserves \definecolor across calls.
  const tex = new TeX({
    packages: ['base', 'ams', 'color', 'boldsymbol'],
    formatError(_tex, error) { throw new Error(error.message) },
  })
  const doc = mathjax.document('', {InputJax: tex, OutputJax: svg})
  const container = doc.convert(source, {display})
  return adaptor.serializeXML(adaptor.firstChild(container))
}
