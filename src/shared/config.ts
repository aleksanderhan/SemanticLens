export const FIELD_CONFIG = { tileSize: 512, patchSize: 16, tileStride: 448, tileOverlap: 64, patchGrid: 32, dimensions: 1152, batchSize: 4, chunkCells: 64 } as const;
export const INDEX_REVISION = 'radseg16-scga-linear4-v2';
export const MODEL_CACHE = 'semanticlens-models-v2';
/**
 * Encoders the app can switch between. Each is a directory written by
 * tools/export_radseg.py --encoder <id>; its manifest.json describes the model.
 */
const env: Record<string, string | undefined> = import.meta.env ?? {};
/** Site root, ending in '/'. A GitHub Pages project site lives under /<repository>/. */
export const SITE_BASE = env.BASE_URL ?? '/';
/**
 * Where the exported model directories are served from. Set VITE_MODEL_BASE at
 * build time to host them elsewhere (they are too large for GitHub Pages); the
 * host must allow cross-origin requests and HTTP range requests.
 */
export const MODEL_ROOT = (env.VITE_MODEL_BASE || `${SITE_BASE}models/`).replace(/\/*$/, '/');
export const ENCODERS = [
    { id: 'radseg-b16', label: 'C-RADIOv3-B · 98M · faster', download: '1.6 GB', base: `${MODEL_ROOT}radseg-b16/` },
    { id: 'radseg-so400m16', label: 'C-RADIOv4-SO400M · 431M · larger', download: '2.4 GB', base: `${MODEL_ROOT}radseg-so400m16/` }
] as const;
export type EncoderId = typeof ENCODERS[number]['id'];
export const DEFAULT_ENCODER: EncoderId = 'radseg-b16';
export const isEncoderId = (value: unknown): value is EncoderId => ENCODERS.some(e => e.id === value);
