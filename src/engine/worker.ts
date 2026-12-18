import type { Command, Event, FieldHeader, Candidate } from '../shared/protocol';
import { INDEX_REVISION, MODEL_CACHE, isEncoderId, type EncoderId } from '../shared/config';
import { chunksFor, fitRect, gridSize, validateDimensions } from '../shared/geometry';
import { createGPU } from './gpu';
import { Renderer } from './render/renderer';
import { Persistence } from './field/persistence';
import { emptyField, indexImage, uploadChunk, uploadSam, type GPUField } from './field/indexer';
import { sha256 } from './models/manifest';
import { createEncoder, describeEncoder, type Encoder } from './models/encoder';
import { validateModel } from './models/validate';
import { Search } from './search/query';
import { extractCandidates, type ScoreGrid } from './search/candidates';
import { Scheduler } from './scheduler';
const send = (message: Event) => self.postMessage(message);
const scheduler = new Scheduler(), storage = new Persistence();
let device: GPUDevice, renderer: Renderer, initialized = false, storageOK = false, lost = false;
let generation = 0, aborted = false, queryId = 0, field: GPUField | undefined, search: Search | undefined, texture: GPUTexture | undefined;
let model: Encoder | undefined, grid: ScoreGrid | undefined, manifestHash = '', activeHash = '', activeName = '', processingGeneration = 0;
/** Largest batch size each model set (by manifest hash) has passed the parity gate with, this session. */
const validated = new Map<string, number>();
let viewport = { width: 1, height: 1, dpr: 1 }, candidates: Candidate[] = [], scores: Float32Array | undefined, valid: Uint8Array | undefined;
let latency = 0, resultQueryId = -1, range: [
    number,
    number
] = [0, 0], warning: string | undefined, thresholdTimer: ReturnType<typeof setTimeout> | undefined;
function release() { clearTimeout(thresholdTimer); resultQueryId = -1; search?.destroy(); search = undefined; field?.destroy(); field = undefined; texture?.destroy(); texture = undefined; scores = undefined; valid = undefined; grid = undefined; candidates = []; renderer?.clear(); }
function discardIncompleteField() { search?.destroy(); search = undefined; field?.destroy(); field = undefined; scores = undefined; valid = undefined; grid = undefined; }
function assertCurrent(g: number) { if (g !== generation || aborted || lost)
    throw new DOMException('Operation cancelled', 'AbortError'); }
function failure(error: unknown, g?: number, requestId?: number) {
    if (g !== undefined && g !== generation)
        return;
    if (error instanceof DOMException && error.name === 'AbortError') {
        send({ type: 'cancelled', generation });
        return;
    }
    send({ type: 'error', generation: g, requestId, code: lost ? 'DEVICE_LOST' : 'ENGINE_ERROR', message: error instanceof Error ? error.message : String(error) });
}
async function library() {
    if (!storageOK) return;
    try { send({ type: 'library', ...await storage.library() }); }
    catch { send({ type: 'notice', message: 'Could not refresh local storage information. Current GPU processing remains available.' }); }
}
function updateCandidates() {
    if (!field || !scores || !valid || !grid)
        return;
    candidates = extractCandidates(scores, valid, grid, field.width, field.height, renderer.overlay.threshold);
    renderer.setCandidates(candidates);
    renderer.draw();
    send({ type: 'queryResult', generation, queryId: resultQueryId, candidates, latency, range, warning });
}
async function open(file: Blob, name: string, g: number, batchSize: number, encoder: EncoderId) {
    processingGeneration = g;
    if (!initialized || lost)
        throw new Error('WebGPU is unavailable. Resolve the GPU error and reload.');
    if (![1, 2, 3, 4].includes(batchSize))
        throw new Error('Batch size must be between 1 and 4.');
    if (!isEncoderId(encoder))
        throw new Error('Unknown encoder.');
    release();
    assertCurrent(g);
    if (!['image/jpeg', 'image/png', 'image/webp'].includes(file.type))
        throw new Error('Choose a JPEG, PNG, or WebP image.');
    const bitmap = await createImageBitmap(file, { imageOrientation: 'from-image', premultiplyAlpha: 'premultiply', colorSpaceConversion: 'default' });
    let width: number, height: number;
    try {
        assertCurrent(g);
        width = bitmap.width;
        height = bitmap.height;
        validateDimensions(width, height, device.limits.maxTextureDimension2D);
        texture = device.createTexture({ size: [width, height], format: 'rgba8unorm', usage: GPUTextureUsage.TEXTURE_BINDING | GPUTextureUsage.COPY_DST | GPUTextureUsage.RENDER_ATTACHMENT });
        device.queue.copyExternalImageToTexture({ source: bitmap }, { texture, premultipliedAlpha: true, colorSpace: 'srgb' }, [width, height]);
    }
    finally {
        bitmap.close();
    }
    renderer.setImage(texture!, width, height);
    renderer.camera = fitRect({ x0: 0, y0: 0, x1: width, y1: height }, viewport.width, viewport.height);
    renderer.draw();
    send({ type: 'imageReady', generation: g, width, height, name });
    activeHash = await sha256(await file.arrayBuffer());
    activeName = name;
    assertCurrent(g);
    let saved = storageOK;
    if (saved)
        try {
            await storage.saveImage({ hash: activeHash, name, width, height, blob: file });
            await library();
        }
        catch {
            saved = false;
            send({ type: 'notice', message: 'Image could not be saved locally. This is an unsaved session.' });
        }
    const loaded = await describeEncoder(encoder);
    assertCurrent(g);
    if (!model || manifestHash !== loaded.hash) {
        // One encoder's sessions at a time: release the previous model set first.
        await model?.dispose();
        model = undefined;
        model = createEncoder(device, loaded.manifest, (message, fraction) => send({ type: 'modelProgress', generation: processingGeneration, message, fraction }));
        manifestHash = loaded.hash;
    }
    const key = `${activeHash}:${manifestHash}:${INDEX_REVISION}:${width}x${height}:black-srgb`;
    let header: FieldHeader = { schemaVersion: 2, sourceHash: activeHash, modelManifestHash: manifestHash, indexRevision: INDEX_REVISION, imageWidth: width, imageHeight: height, gridWidth: gridSize(width), gridHeight: gridSize(height), patchSize: 16, dimensions: model.manifest.dimensions, dtype: 'float16', chunkCells: 64, complete: false };
    let cached = false;
    if (saved) {
        const previous = await storage.header(key);
        assertCurrent(g);
        if (previous?.complete) {
            for (const k of Object.keys(header) as (keyof FieldHeader)[])
                if (k !== 'complete' && previous[k] !== header[k])
                    throw new Error('Cached field metadata is inconsistent. Delete the image cache and reopen.');
            field = emptyField(width, height);
            for (const c of chunksFor(header.gridWidth, header.gridHeight)) {
                assertCurrent(g);
                const savedChunk = await storage.chunk(key, c.x, c.y);
                if (!savedChunk || savedChunk.x !== c.x || savedChunk.y !== c.y || savedChunk.width !== c.width || savedChunk.height !== c.height)
                    throw new Error('Cached field chunk missing or corrupt. Delete the image cache and reopen.');
                field.chunks.push(uploadChunk(device, savedChunk, header.dimensions));
            }
            const sam = await storage.extra(key, 'sam');
            if (!sam)
                throw new Error('Cached mask embedding missing. Delete the image cache and reopen.');
            field.sam = uploadSam(device, sam);
            header = previous;
            cached = true;
        }
    }
    if (!cached) {
        if ((validated.get(manifestHash) ?? 0) < batchSize) {
            await validateModel(device, model, batchSize, (message, fraction) => send({ type: 'modelProgress', generation: g, message, fraction }), () => g !== generation || aborted || lost);
            validated.set(manifestHash, batchSize);
            assertCurrent(g);
        }
        if (saved)
            try {
                await storage.deleteField(key);
                await storage.setHeader(key, header);
            }
            catch {
                saved = false;
                send({ type: 'notice', message: 'Index storage is unavailable. This will be an unsaved session.' });
            }
        try {
            const store = async (write: () => Promise<void>) => { if (saved)
                try {
                    await write();
                }
                catch {
                    saved = false;
                    send({ type: 'notice', message: 'Storage quota exceeded. The current field is usable but will not be saved.' });
                } };
            const built = await indexImage(device, texture!, width, height, model, batchSize, () => g !== generation || aborted || lost, (done, total, elapsed) => send({ type: 'indexProgress', generation: g, done, total, elapsed }),
                message => send({ type: 'modelProgress', generation: g, message }), c => store(() => storage.putChunk(key, c)));
            field = built.field;
            await store(() => storage.putExtra(key, 'sam', built.sam));
            assertCurrent(g);
            header.complete = true;
            if (saved)
                try {
                    await storage.setHeader(key, header);
                }
                catch {
                    saved = false;
                    send({ type: 'notice', message: 'The completed index could not be saved. Current search remains available.' });
                }
            if (!saved && storageOK)
                await storage.deleteField(key).catch(() => { });
        }
        catch (error) {
            if (storageOK)
                await storage.deleteField(key).catch(() => { });
            throw error;
        }
    }
    assertCurrent(g);
    search = await Search.create(device, field!, model);
    assertCurrent(g);
    send({ type: 'fieldReady', generation: g, header, cached, saved, encoder: model.manifest.label });
    await library();
}
self.onmessage = (event: MessageEvent<Command>) => {
    const m = event.data;
    if (m.type === 'init') {
        scheduler.enqueue(async () => {
            viewport = { width: m.width, height: m.height, dpr: m.dpr };
            const gpu = await createGPU();
            device = gpu.device;
            device.lost.then(info => { lost = true; aborted = true; send({ type: 'error', code: 'DEVICE_LOST', message: `GPU device lost: ${info.message}. Reload the page to continue.` }); });
            device.addEventListener('uncapturederror', e => { lost = true; aborted = true; send({ type: 'error', code: 'GPU_VALIDATION', message: `GPU validation failed: ${e.error.message}. Reload after fixing the reported incompatibility.` }); });
            renderer = await Renderer.create(device, m.canvas);
            renderer.resize(m.width, m.height, m.dpr);
            initialized = true;
            try {
                await storage.open();
                storageOK = true;
                await library();
            }
            catch {
                send({ type: 'notice', message: 'Local storage unavailable. Images and indexes will not persist.' });
            }
            send({ type: 'ready', adapter: gpu.adapter });
        }, e => failure(e, undefined, m.requestId));
        return;
    }
    if (m.type === 'openImage' || m.type === 'reopen') {
        generation = m.generation;
        queryId = 0;
        aborted = false;
        const g = generation;
        scheduler.enqueue(async () => { assertCurrent(g); if (m.type === 'openImage')
            await open(m.file, m.name, g, m.batchSize, m.encoder);
        else {
            const image = await storage.image(m.hash);
            if (!image)
                throw new Error('Saved image is no longer available.');
            await open(image.blob, image.name, g, m.batchSize, m.encoder);
        } }, e => { if (g === generation)
            discardIncompleteField(); failure(e, g, m.requestId); });
        return;
    }
    if (m.type === 'closeImage') {
        generation = m.generation;
        aborted = true;
        const g = generation;
        scheduler.enqueue(async () => {
            if (g !== generation) return;
            release();
            send({ type: 'closed', generation: g });
        }, e => failure(e, g));
        return;
    }
    if ('generation' in m && m.generation !== generation)
        return;
    if (m.type === 'cancelIndex') {
        aborted = true;
        return;
    }
    if (m.type === 'setView') {
        viewport = { width: m.width, height: m.height, dpr: m.dpr };
        if (renderer) {
            renderer.camera = m.camera;
            renderer.resize(m.width, m.height, m.dpr);
        }
        return;
    }
    if (m.type === 'setOverlay') {
        if (renderer) {
            renderer.overlay = m.overlay;
            renderer.draw();
            clearTimeout(thresholdTimer);
            thresholdTimer = setTimeout(updateCandidates, 100);
        }
        return;
    }
    if (m.type === 'selectCandidate') {
        const candidate = candidates.find(c => c.id === m.id);
        if (candidate) {
            renderer.selected = candidate.box;
            renderer.draw();
            send({ type: 'fit', generation, rect: candidate.box });
        }
        return;
    }
    if (m.type === 'queryText' || m.type === 'queryRegion') {
        queryId = m.queryId;
        const q = queryId, g = generation;
        scheduler.enqueue(async () => {
            if (g !== generation || q !== queryId)
                return;
            assertCurrent(g);
            if (!search)
                throw new Error('Index this image before searching.');
            processingGeneration = g;
            const started = performance.now();
            const result = m.type === 'queryText' ? await search.text(m.text, m.selection) : await search.region(m.rect);
            if (g !== generation || q !== queryId) {
                result.gpuScores.destroy();
                return;
            }
            search.commit(result.gpuScores);
            resultQueryId = q;
            scores = result.scores;
            valid = result.valid;
            range = result.range;
            warning = 'warning' in result && typeof result.warning === 'string' ? result.warning : undefined;
            latency = performance.now() - started;
            grid = result.grid;
            renderer.setScores(search.scores, result.grid);
            if (m.type === 'queryRegion')
                renderer.selected = m.rect;
            updateCandidates();
        }, e => { if (q === queryId)
            failure(e, g, m.requestId); });
        return;
    }
    scheduler.enqueue(async () => {
        if (m.type === 'library')
            await library();
        if (m.type === 'clearModels') {
            await caches.delete(MODEL_CACHE);
            send({ type: 'notice', message: 'Downloaded model cache cleared. Loaded GPU sessions remain available until reload.' });
            await library();
        }
        if (m.type === 'deleteImage') {
            await storage.deleteImage(m.hash);
            send({ type: 'notice', message: `Deleted local image and indexes${m.hash === activeHash ? ` for ${activeName}` : ''}.` });
            await library();
        }
    }, e => failure(e));
};
