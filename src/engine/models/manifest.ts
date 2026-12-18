import { MODEL_CACHE } from '../../shared/config';
export interface Artifact {
    path: string;
    sha256: string;
    bytes: number;
}
export type GraphKind = 'vision' | 'sam_vision' | 'head' | 'text' | 'sam_decoder';
export interface GraphSpec {
    path: string;
    /** Weight file under onnx/ shared by graphs that name the same one. */
    externalData: string | null;
    inputs: Record<string, {
        type: 'float16' | 'float32';
        shape: number[];
        fixture: string;
    }>;
    outputs: Record<string, {
        shape: number[];
        fixture: string;
    }>;
}
export interface Manifest {
    schemaVersion: 3;
    /** URL directory the manifest was loaded from; set by loadManifest, not stored. */
    base: string;
    /** Which Encoder implementation runs this model set. */
    family: 'radseg';
    id: string;
    label: string;
    checkpoint: string;
    revision: string;
    precision: 'float16';
    embeddingSpace: string;
    patchSize: 16;
    /** Backbone feature width; the language field has `dimensions`. */
    width: number;
    /** Language feature width: the stored field and the text feature. */
    dimensions: number;
    tileSize: 512;
    sequenceLength: 64;
    headRows: 1024;
    artifacts: Artifact[];
    aggregation: {
        scale: number;
    };
    /** Prompt ensemble, and how a similarity becomes a 0..1 score within one image. */
    query: {
        templates: string[];
        score: {
            center: number;
            slope: number;
        };
    };
    sam: {
        side: 1024;
        grid: 64;
        channels: 256;
        maskSide: 256;
        threshold: number;
        maskScale: number;
        iou: number;
        minimumCells: number;
        maximumRegions: number;
    };
    tokenizer: {
        addSpecialTokens: boolean;
        padId: number;
        eosId: number;
        vocabulary: number;
        /** Width of one row of the token embedding table. */
        width: number;
        embeddings: string;
    };
    graphs: Record<GraphKind, GraphSpec>;
}
export const GRAPHS: GraphKind[] = ['vision', 'sam_vision', 'head', 'text', 'sam_decoder'];
export async function sha256(data: ArrayBuffer) {
    return Array.from(new Uint8Array(await crypto.subtle.digest('SHA-256', data)), n => n.toString(16).padStart(2, '0')).join('');
}
export async function loadManifest(base: string): Promise<{
    manifest: Manifest;
    hash: string;
}> {
    const response = await fetch(`${base}manifest.json`, { cache: 'no-cache' });
    if (!response.ok || response.headers.get('content-type')?.includes('text/html'))
        throw new Error(`Model assets are missing at ${base}. Run the offline exporter for this encoder as described in README.md, then reopen this image. The viewer remains available.`);
    const data = await response.arrayBuffer();
    let m: Manifest;
    try {
        m = JSON.parse(new TextDecoder().decode(data));
    }
    catch {
        throw new Error('Model manifest is missing or not valid JSON. See README.md for model setup.');
    }
    if (m.schemaVersion !== 3 || typeof m.family !== 'string' || typeof m.id !== 'string' || typeof m.label !== 'string' || !m.checkpoint || !/^[0-9a-f]{40}$/.test(m.revision) || m.precision !== 'float16' || m.patchSize !== 16 || !(m.width >= 128 && m.width <= 4096) || m.width % 128 || !(m.dimensions >= 128 && m.dimensions <= 2048) || m.dimensions % 128 || m.tileSize !== 512 || m.sequenceLength !== 64 || m.headRows !== 1024 || !m.embeddingSpace || !m.tokenizer || !Array.isArray(m.artifacts))
        throw new Error('Incompatible model manifest. Expected the 512 / 16 FP16 export contract, schema 3; re-run tools/export_radseg.py for this encoder.');
    for (const a of m.artifacts)
        if (!/^[a-zA-Z0-9_./-]+$/.test(a.path) || a.path.includes('..') || a.path.startsWith('/') || !/^[a-f0-9]{64}$/.test(a.sha256) || !Number.isSafeInteger(a.bytes) || a.bytes < 1)
            throw new Error('Invalid model artifact record.');
    if (new Set(m.artifacts.map(a => a.path)).size !== m.artifacts.length)
        throw new Error('Duplicate model artifact paths.');
    const required = ['tokenizer.json', 'tokenizer_config.json', 'tokenizer_fixtures.json', m.tokenizer.embeddings];
    for (const kind of GRAPHS) {
        const g = m.graphs?.[kind];
        if (!g || typeof g.path !== 'string' || !g.inputs || !g.outputs)
            throw new Error(`Model manifest does not describe the ${kind} graph.`);
        required.push(g.path, ...Object.values(g.inputs).map(i => i.fixture), ...Object.values(g.outputs).map(o => o.fixture));
        if (g.externalData)
            required.push(`onnx/${g.externalData}`);
    }
    for (const path of required)
        if (!m.artifacts.some(a => a.path === path))
            throw new Error(`Missing artifact ${path} in manifest.`);
    const q = m.query, r = m.sam;
    if (!q || !Array.isArray(q.templates) || !q.templates.length || !q.templates.every(t => typeof t === 'string' && t.includes('{}')) || !(q.score?.slope > 0) || !Number.isFinite(q.score.center) || !(m.aggregation?.scale > 0))
        throw new Error('Model manifest has no valid query scoring block. Re-run the offline exporter.');
    if (!r || r.side !== 1024 || r.grid !== 64 || r.channels !== 256 || r.maskSide !== 256 || !(r.threshold > 0) || !(r.maskScale > 0) || !(r.iou > 0) || !(r.minimumCells >= 1) || !(r.maximumRegions >= 1))
        throw new Error('Model manifest has no valid mask refinement block. Re-run the offline exporter.');
    if (!(m.tokenizer.vocabulary > 0) || !(m.tokenizer.width > 0) || !Number.isInteger(m.tokenizer.padId) || !Number.isInteger(m.tokenizer.eosId))
        throw new Error('Model manifest has no valid tokenizer block. Re-run the offline exporter.');
    m.base = base;
    return { manifest: m, hash: await sha256(data) };
}
/** Reports a stage; `fraction` (0-1) is given while a download is under way. */
export type Progress = (message: string, fraction?: number) => void;
/** Reads a response body of a known size, reporting as it arrives. */
async function download(response: Response, size: number, report: (received: number) => void) {
    const reader = response.body?.getReader();
    if (!reader)
        return response.arrayBuffer();
    const bytes = new Uint8Array(size);
    let received = 0, shown = 0;
    for (;;) {
        const { done, value } = await reader.read();
        if (done)
            break;
        if (received + value.length > size) {
            await reader.cancel();
            return new ArrayBuffer(0);
        }
        bytes.set(value, received);
        received += value.length;
        if (performance.now() - shown > 100) {
            shown = performance.now();
            report(received);
        }
    }
    return received === size ? bytes.buffer : new ArrayBuffer(0);
}
export async function artifact(m: Manifest, path: string, progress: Progress): Promise<ArrayBuffer> {
    const a = m.artifacts.find(a => a.path === path);
    if (!a)
        throw new Error(`Artifact ${path} is absent from manifest.`);
    let cache: Cache | undefined;
    try {
        cache = await caches.open(MODEL_CACHE);
    }
    catch {
        progress('Model cache unavailable; assets will be read from local files.');
    }
    const key = new URL(`/__model_hash__/${a.sha256}`, location.origin).href;
    let response = await cache?.match(key);
    const cached = !!response;
    const size = `${(a.bytes / 1024 ** 2).toFixed(1)} MiB`;
    if (!response) {
        progress(`Downloading model file ${path} · ${size} · kept in this browser afterwards`, 0);
        response = await fetch(m.base + path);
    }
    if (!response.ok)
        throw new Error(`Missing model asset ${path}. Run tools/export_radseg.py first.`);
    // One artifact at a time. No full model/field copies retained in application state.
    if (cached)
        progress(`Reading cached ${path} · ${size}`);
    const bytes = cached ? await response.arrayBuffer() : await download(response, a.bytes, received => progress(`Downloading model file ${path} · ${(received / 1024 ** 2).toFixed(1)} of ${size} · kept in this browser afterwards`, received / a.bytes));
    if (!cached)
        progress(`Verifying ${path} · ${size}`);
    if (bytes.byteLength !== a.bytes || await sha256(bytes) !== a.sha256) {
        await cache?.delete(key);
        throw new Error(`Integrity check failed for ${path}. Regenerate the model assets.`);
    }
    if (!cached && cache)
        try {
            await cache.put(key, new Response(bytes));
        }
        catch {
            progress('Model cache is full. Local model assets remain usable.');
        }
    return bytes;
}
/**
 * Rows of the token embedding table, read with HTTP range requests so the
 * table (over half a gigabyte) is never held in memory. Returns raw FP16 bits per row.
 */
export async function tableRows(m: Manifest, ids: number[], known: Map<number, Uint16Array>) {
    const bytes = m.tokenizer.width * 2, url = m.base + m.tokenizer.embeddings;
    await Promise.all([...new Set(ids)].filter(id => !known.has(id)).map(async (id) => {
        if (!Number.isInteger(id) || id < 0 || id >= m.tokenizer.vocabulary)
            throw new Error('Tokenizer produced an id outside the embedding table.');
        const response = await fetch(url, { headers: { Range: `bytes=${id * bytes}-${(id + 1) * bytes - 1}` } });
        const data = await response.arrayBuffer();
        if (response.status !== 206 || data.byteLength !== bytes)
            throw new Error('The model server must support HTTP range requests for the token embedding table.');
        known.set(id, new Uint16Array(data));
    }));
    return known;
}
