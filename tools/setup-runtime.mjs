import { spawnSync } from 'node:child_process';
import { cp, mkdir, access } from 'node:fs/promises';
import { fileURLToPath } from 'node:url';
const root = fileURLToPath(new URL('../', import.meta.url));
const result = spawnSync('npm', ['install', '--ignore-scripts', '--no-audit', '--no-fund', '--prefix', `${root}tools/runtime`], { stdio: 'inherit' });
if (result.status !== 0) process.exit(result.status || 1);
for (const [source, target] of [
  ['onnxruntime-web/dist', 'ort'], ['@huggingface/transformers/dist', 'transformers']
]) {
  await mkdir(`${root}public/vendor/${target}`, { recursive: true });
  await cp(`${root}tools/runtime/node_modules/${source}`, `${root}public/vendor/${target}`, { recursive: true });
}
await access(`${root}public/vendor/ort/ort.webgpu.min.mjs`);
await access(`${root}public/vendor/transformers/transformers.min.js`);
console.log('Pinned browser runtime copied to public/vendor. Rebuild if using npm run preview.');
