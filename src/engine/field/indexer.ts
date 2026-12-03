import { buffer, dispatch, pipeline, readBuffer, uniform } from '../gpu';
import { chunksFor, gridSize, samSize, tilesFor, type ChunkLayout } from '../../shared/geometry';
import type { Encoder } from '../models/encoder';
import { halves } from '../models/validate';
import type { SavedChunk } from './persistence';
import preprocess from '../shaders/preprocess.wgsl?raw';
import accumulate from '../shaders/accumulate.wgsl?raw';
import prepare from '../shaders/aggregate-prepare.wgsl?raw';
import mean from '../shaders/aggregate-mean.wgsl?raw';
import weigh from '../shaders/aggregate-weights.wgsl?raw';
import apply from '../shaders/aggregate-apply.wgsl?raw';
import gather from '../shaders/gather.wgsl?raw';
import samPreprocess from '../shaders/sam-preprocess.wgsl?raw';
const TILE = 512, PATCH = 16, ROWS = 1024, SAM = 1024, SAM_BYTES = 256 * 64 * 64 * 2;
export interface GPUChunk extends ChunkLayout {
    features: GPUBuffer;
    valid: GPUBuffer;
}
export interface GPUField {
    chunks: GPUChunk[];
    /** SAM image embedding, FP16 [256,64,64], for mask refinement. */
    sam?: GPUBuffer;
    width: number;
    height: number;
    gridWidth: number;
    gridHeight: number;
    destroy(): void;
}
export function emptyField(width: number, height: number): GPUField {
    return { chunks: [], width, height, gridWidth: gridSize(width), gridHeight: gridSize(height), destroy() {
            for (const c of this.chunks) {
                c.features.destroy();
                c.valid.destroy();
            }
            this.chunks = [];
            this.sam?.destroy();
            this.sam = undefined;
        } };
}
export function uploadChunk(device: GPUDevice, c: SavedChunk, DIMENSIONS: number): GPUChunk {
    if (c.features.byteLength !== c.width * c.height * DIMENSIONS * 2 || c.valid.length !== c.width * c.height || c.valid.some(v => v !== 1))
        throw new Error('Invalid or incomplete cached field chunk. Delete this image from local storage and reopen.');
    const features = buffer(device, c.features.byteLength), valid = buffer(device, c.valid.length * 4);
    device.queue.writeBuffer(features, 0, c.features);
    device.queue.writeBuffer(valid, 0, Uint32Array.from(c.valid));
    return { x: c.x, y: c.y, width: c.width, height: c.height, features, valid };
}
export function uploadSam(device: GPUDevice, data: ArrayBuffer) {
    if (data.byteLength !== SAM_BYTES)
        throw new Error('Cached mask embedding is corrupt. Delete this image from local storage and reopen.');
    const sam = buffer(device, SAM_BYTES, 'SAM image embedding');
    device.queue.writeBuffer(sam, 0, data);
    return sam;
}
/** Largest cell count whose image-wide feature buffers fit this GPU's limits. */
export function maximumCells(device: GPUDevice, WIDTH: number) {
    return Math.floor(Math.min(device.limits.maxStorageBufferBindingSize, device.limits.maxBufferSize) / (WIDTH * 4));
}
/**
 * Build the semantic field of one image:
 *   tiles -> backbone features, blended where tiles overlap
 *   -> self-correlating aggregation over the whole image -> language head per cell,
 * plus one SAM image embedding of the whole image for query-time mask refinement.
 */
export async function indexImage(device: GPUDevice, source: GPUTexture, width: number, height: number, model: Encoder, batchSize: number, cancelled: () => boolean, progress: (done: number, total: number, elapsed: number) => void, stage: (message: string) => void, persist: (chunk: SavedChunk) => Promise<void>) {
    const field = emptyField(width, height), tiles = tilesFor(width, height), layouts = chunksFor(field.gridWidth, field.gridHeight);
    const gw = field.gridWidth, gh = field.gridHeight, n = gw * gh, WIDTH = model.manifest.width, DIMENSIONS = model.manifest.dimensions, width_ = { WIDTH };
    if (n > maximumCells(device, WIDTH))
        throw new Error('This image is too large for image-wide feature aggregation on this GPU. Choose a smaller source image.');
    const check = () => { if (cancelled())
        throw new DOMException('Indexing cancelled', 'AbortError'); };
    const made: GPUBuffer[] = [], scratch = (size: number, label: string) => { const b = buffer(device, size, label); made.push(b); return b; };
    const started = performance.now();
    try {
        const [pre, merge, prep, sum, weights, applied, rows, samPre] = await Promise.all([pipeline(device, preprocess, 'preprocess'), pipeline(device, accumulate, 'merge', width_),
            pipeline(device, prepare, 'aggregate prepare', width_), pipeline(device, mean, 'aggregate mean', width_), pipeline(device, weigh, 'aggregate weights', width_), pipeline(device, apply, 'aggregate apply', width_),
            pipeline(device, gather, 'head gather', width_), pipeline(device, samPreprocess, 'SAM preprocess')]);
        await model.visionReady();
        const input = scratch(batchSize * 3 * TILE * TILE * 2, 'vision input'), output = scratch(batchSize * ROWS * WIDTH * 2, 'vision output');
        const features = scratch(n * WIDTH * 4, 'image features'), blend = scratch(n * 4, 'blend weights');
        for (let offset = 0; offset < tiles.length; offset += batchSize) {
            check();
            const batch = tiles.slice(offset, offset + batchSize), values = [width, height, batch.length, 0];
            for (let i = 0; i < 4; i++)
                values.push(batch[i]?.x || 0, batch[i]?.y || 0, 0, 0);
            const params = uniform(device, values), e = device.createCommandEncoder();
            dispatch(device, e, pre, [source.createView(), input, params], Math.ceil(batch.length * TILE * TILE / 256));
            device.queue.submit([e.finish()]);
            try {
                await model.run('vision', { pixel_values: input }, { patch_features: output }, batch.length);
            }
            finally {
                params.destroy();
            }
            check();
            const command = device.createCommandEncoder(), uniforms = batch.map((tile, bi) => uniform(device, [gw, gh, bi, 0, tile.x / PATCH, tile.y / PATCH, 0, 0,
                Number(tile.x > 0), Number(tile.x + TILE < width), Number(tile.y > 0), Number(tile.y + TILE < height)]));
            for (const u of uniforms)
                dispatch(device, command, merge, [output, features, blend, u], ROWS);
            device.queue.submit([command.finish()]);
            // GPU resources may be destroyed after submission; queued commands retain them.
            uniforms.forEach(u => u.destroy());
            await device.queue.onSubmittedWorkDone();
            progress(offset + batch.length, tiles.length, performance.now() - started);
            await new Promise(resolve => setTimeout(resolve, 0));
        }
        // Self-correlating global aggregation (RADSeg SCGA): every cell becomes the
        // mean of the cells that resemble it more than the average pair does.
        stage('Aggregating features across the image');
        const unit = scratch(n * WIDTH * 4, 'unit features'), validity = scratch(n * 4, 'cell validity'), total = scratch(WIDTH * 4, 'unit sum');
        const count = uniform(device, [n, 0, 0, 0]);
        let e = device.createCommandEncoder();
        dispatch(device, e, prep, [features, blend, unit, validity], Math.min(n, 32768), Math.ceil(n / 32768));
        dispatch(device, e, sum, [unit, total, count], WIDTH / 64);
        device.queue.submit([e.finish()]);
        count.destroy();
        if (new Uint32Array(await readBuffer(device, validity)).some(v => v !== 1))
            throw new Error('The model produced invalid semantic cells. Index discarded; check the FP16 export for non-finite or zero vectors.');
        const pairMean = new Float32Array(await readBuffer(device, total)).reduce((s, v) => s + v * v, 0) / (n * n);
        const block = Math.max(1, Math.min(256, Math.floor(maximumCells(device, WIDTH) * WIDTH / n)));
        const pair = scratch(block * n * 4, 'aggregation weights'), aggregated = scratch(n * WIDTH * 2, 'aggregated features');
        for (let row0 = 0; row0 < n; row0 += block) {
            check();
            const rowCount = Math.min(block, n - row0), data = new ArrayBuffer(32), view = new DataView(data);
            [n, row0, rowCount, 0].forEach((v, i) => view.setUint32(i * 4, v, true));
            view.setFloat32(16, pairMean, true);
            view.setFloat32(20, model.manifest.aggregation.scale, true);
            const u = buffer(device, 32, 'parameters', GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST);
            device.queue.writeBuffer(u, 0, data);
            e = device.createCommandEncoder();
            dispatch(device, e, weights, [unit, pair, u], Math.ceil(n / 64), rowCount);
            dispatch(device, e, applied, [pair, features, aggregated, u], WIDTH / 64, rowCount);
            device.queue.submit([e.finish()]);
            u.destroy();
            await device.queue.onSubmittedWorkDone();
            stage(`Aggregating features across the image · ${Math.round(100 * Math.min(n, row0 + block) / n)}%`);
        }
        // Language head, one field chunk at a time.
        stage('Projecting features into the text space');
        const headInput = scratch(ROWS * WIDTH * 2, 'head input'), headOutput = scratch(ROWS * DIMENSIONS * 2, 'head output'), value = halves();
        for (const c of layouts) {
            check();
            const cells = c.width * c.height, chunk = { ...c, features: buffer(device, cells * DIMENSIONS * 2), valid: buffer(device, cells * 4) };
            field.chunks.push(chunk);
            for (let row0 = 0; row0 < cells; row0 += ROWS) {
                const u = uniform(device, [c.x, c.y, c.width, c.height, gw, gh, row0, 0]);
                e = device.createCommandEncoder();
                dispatch(device, e, rows, [aggregated, headInput, u], ROWS);
                device.queue.submit([e.finish()]);
                u.destroy();
                await model.run('head', { features: headInput }, { language_features: headOutput });
                e = device.createCommandEncoder();
                e.copyBufferToBuffer(headOutput, 0, chunk.features, row0 * DIMENSIONS * 2, Math.min(ROWS, cells - row0) * DIMENSIONS * 2);
                device.queue.submit([e.finish()]);
            }
            const data = await readBuffer(device, chunk.features), bits = new Uint16Array(data);
            for (let cell = 0; cell < cells; cell++) {
                let norm = 0;
                for (let d = 0; d < DIMENSIONS; d++) {
                    const v = value[bits[cell * DIMENSIONS + d]];
                    norm += v * v;
                }
                if (!(Math.abs(Math.sqrt(norm) - 1) < .01))
                    throw new Error('The model produced invalid semantic cells. Index discarded; check the FP16 export for non-finite or zero vectors.');
            }
            const valid = new Uint8Array(cells).fill(1);
            device.queue.writeBuffer(chunk.valid, 0, Uint32Array.from(valid));
            await persist({ ...c, valid, features: data });
        }
        // SAM image embedding of the whole image.
        check();
        stage('Encoding the image for mask refinement');
        const size = samSize(width, height), pixels = scratch(3 * SAM * SAM * 2, 'SAM input'), mask = scratch(64 * 64 * 2, 'SAM valid cells');
        const cover = new Uint16Array(64 * 64);
        for (let y = 0; y < size.height / PATCH; y++)
            cover.fill(0x3c00, y * 64, y * 64 + size.width / PATCH);
        device.queue.writeBuffer(mask, 0, cover);
        const u = uniform(device, [size.width, size.height, 0, 0]), sampler = device.createSampler({ magFilter: 'linear', minFilter: 'linear' });
        e = device.createCommandEncoder();
        dispatch(device, e, samPre, [source.createView(), sampler, pixels, u], SAM / 16, SAM / 16);
        device.queue.submit([e.finish()]);
        u.destroy();
        field.sam = buffer(device, SAM_BYTES, 'SAM image embedding');
        await model.run('sam_vision', { pixel_values: pixels, valid: mask }, { image_embeddings: field.sam });
        const embedding = await readBuffer(device, field.sam);
        if (new Uint16Array(embedding).some(b => (b & 0x7c00) === 0x7c00))
            throw new Error('The model produced a non-finite mask embedding. Index discarded.');
        return { field, sam: embedding };
    }
    catch (error) {
        field.destroy();
        throw error;
    }
    finally {
        made.forEach(b => b.destroy());
    }
}
