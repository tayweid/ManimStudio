// Test a by-name install with the micropip shipped by the chosen Pyodide.
// work=$(mktemp -d)
// npm install --prefix "$work" --no-save --no-package-lock --ignore-scripts pyodide@0.29.5
// NODE_PATH="$work/node_modules" node tests/check_pyodide.cjs \
//   dist/packages/manims-*-py3-none-any.whl dist/packages/manims_quickjs-*.whl
const assert = require('node:assert/strict');
const { createHash } = require('node:crypto');
const { once } = require('node:events');
const { readFileSync } = require('node:fs');
const { createServer } = require('node:http');
const { basename, join } = require('node:path');
const { loadPyodide } = require('pyodide');

async function main() {
  const files = process.argv.slice(2);
  assert(files.length >= 2, 'Pass the graphics and QuickJS candidate wheels');
  const [graphics, ...bindings] = files.map(file => basename(file));
  assert.match(graphics, /^manims-.*-py3-none-any\.whl$/);
  for (const name of bindings) assert.match(name, /^manims_quickjs-.*-pyemscripten_\d+_\d+_wasm32\.whl$/);
  const py = await loadPyodide();
  const abi = py.lockfile.info.abi_version;
  const binding = bindings.find(name => name.endsWith(`-pyemscripten_${abi}_wasm32.whl`));
  assert(binding, `Missing QuickJS wheel for Pyodide ABI ${abi}`);
  await py.loadPackage('micropip');
  py.FS.writeFile('check_install.py', readFileSync(join(__dirname, 'check_install.py')));

  // Serve only the candidates. The rest resolve through Pyodide and PyPI.
  const routes = new Map();
  const downloaded = new Set();
  const server = createServer((req, res) => {
    const body = routes.get(req.url);
    if (!body) return res.writeHead(404).end();
    if (Buffer.isBuffer(body)) {
      downloaded.add(req.url);
      return res.end(body);
    }
    res.setHeader('Content-Type', 'application/vnd.pypi.simple.v1+json');
    res.end(JSON.stringify(body));
  });
  server.listen(0, '127.0.0.1');
  await once(server, 'listening');
  try {
    const origin = 'http://127.0.0.1:' + server.address().port;
    for (const file of files) {
      const filename = basename(file);
      const name = filename.split('-')[0].replaceAll('_', '-');
      const bytes = readFileSync(file);
      const sha256 = createHash('sha256').update(bytes).digest('hex');
      routes.set('/' + filename, bytes);
      const path = '/simple/' + name + '/';
      if (!routes.has(path)) routes.set(path, { name, meta: { 'api-version': '1.1' }, files: [] });
      routes.get(path).files.push({ filename, url: origin + '/' + filename, hashes: { sha256 } });
    }
    py.globals.set('index', origin + '/simple');
    await py.runPythonAsync(`
import micropip
await micropip.install("manims", index_urls=[index, "PYPI"])
from check_install import graphics
graphics()
`);
    assert.deepEqual(downloaded, new Set(['/' + graphics, '/' + binding]));
    console.log('Pyodide', py.version, 'graphics and math OK', graphics, binding);
  } finally {
    server.close();
  }
}

main().catch(error => { console.error(error); process.exitCode = 1; });
