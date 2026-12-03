import { defineConfig } from 'vite';
// BASE_PATH is the site root, for example /SemanticLens/ on a GitHub Pages project site.
export default defineConfig({ base: process.env.BASE_PATH || '/', worker: { format: 'es' }, build: { target: 'es2022' },
  server: { headers: { 'Cross-Origin-Opener-Policy': 'same-origin', 'Cross-Origin-Embedder-Policy': 'require-corp' } },
  preview: { headers: { 'Cross-Origin-Opener-Policy': 'same-origin', 'Cross-Origin-Embedder-Policy': 'require-corp' } }
});
