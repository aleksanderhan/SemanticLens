import test from 'node:test';
import assert from 'node:assert/strict';
import { readFile, mkdtemp, rm } from 'node:fs/promises';
import { tmpdir } from 'node:os';
import { join } from 'node:path';
import { Readable, Writable } from 'node:stream';
import vm from 'node:vm';
import ts from 'typescript';
import { createServer } from 'vite';

// Exercise Vite's real transforms and static middleware without opening a port.
// This test needs the files produced by npm run setup:runtime.
test('both runtime imports reach static public files without Vite import queries', async t => {
  const paths = ['/vendor/ort/ort.webgpu.min.mjs', '/vendor/transformers/transformers.min.js'];
  let expected;
  try { expected = await Promise.all(paths.map(path => readFile(`public${path}`))); }
  catch (error) {
    if (error.code !== 'ENOENT') throw error;
    t.skip('Run npm run setup:runtime before this integration check.');
    return;
  }
  const cacheDir = await mkdtemp(join(tmpdir(), 'semanticlens-vite-test-'));
  const server = await createServer({
    cacheDir,
    server: { middlewareMode: true, hmr: false, ws: false, watch: null },
    optimizeDeps: { noDiscovery: true, include: [] },
  });
  try {
    const transformed = await server.transformRequest('/src/engine/models/radseg.ts');
    const ast = ts.createSourceFile('radseg.js', transformed.code, ts.ScriptTarget.Latest, true);
    const initializers = [];
    function visit(node) {
      if (ts.isVariableDeclaration(node) && node.name.getText(ast) === 'url') {
        initializers.push(node.initializer.getText(ast));
      }
      ts.forEachChild(node, visit);
    }
    visit(ast);
    assert.equal(initializers.length, 2);

    // Use the installed Vite client's helper, not a duplicate of its behavior.
    const client = await readFile('node_modules/vite/dist/client/client.mjs', 'utf8');
    const clientAst = ts.createSourceFile('client.js', client, ts.ScriptTarget.Latest, true);
    const helper = clientAst.statements.find(node => ts.isFunctionDeclaration(node) && node.name?.text === 'injectQuery');
    assert.ok(helper);
    const injectQuery = vm.runInNewContext(`(${helper.getText(clientAst)})`, { URL });
    // Confirm the test reproduces the old, broken root-relative behavior.
    assert.equal(injectQuery(paths[0], 'import'), `${paths[0]}?import`);

    for (let i = 0; i < paths.length; i++) {
      const url = vm.runInNewContext(initializers[i], { URL, SITE_BASE: '/', location: { origin: 'http://localhost:5173' } });
      assert.equal(url, `http://localhost:5173${paths[i]}`);
      const requestUrl = new URL(injectQuery(url, 'import'));
      assert.equal(requestUrl.search, '');
      const response = await request(server, requestUrl.pathname);
      assert.equal(response.status, 200);
      assert.match(response.headers.get('content-type'), /javascript/);
      assert.deepEqual(response.body, expected[i], 'Runtime must be served unchanged, without plugin transforms');
    }
  } finally {
    await server.close();
    await rm(cacheDir, { recursive: true, force: true });
  }
});

function request(server, url) {
  return new Promise((resolve, reject) => {
    const chunks = [], headers = new Map();
    const req = Object.assign(Readable.from([]), {
      url, method: 'GET', headers: { host: 'localhost:5173', 'sec-fetch-dest': 'script' },
    });
    const res = new Writable({ write(chunk, encoding, callback) { chunks.push(Buffer.from(chunk)); callback(); } });
    res.statusCode = 200;
    res.setHeader = (key, value) => headers.set(key.toLowerCase(), value);
    res.getHeader = key => headers.get(key.toLowerCase());
    res.removeHeader = key => headers.delete(key.toLowerCase());
    res.writeHead = (status, values = {}) => {
      res.statusCode = status;
      for (const [key, value] of Object.entries(values)) res.setHeader(key, value);
      return res;
    };
    const timeout = setTimeout(() => reject(new Error(`Static request timed out: ${url}`)), 5000);
    res.on('finish', () => { clearTimeout(timeout); resolve({ status: res.statusCode, headers, body: Buffer.concat(chunks) }); });
    res.on('error', error => { clearTimeout(timeout); reject(error); });
    server.middlewares(req, res, error => {
      clearTimeout(timeout);
      reject(error || new Error(`Static request was not handled: ${url}`));
    });
  });
}
