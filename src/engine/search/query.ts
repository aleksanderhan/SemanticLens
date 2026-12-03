import type { GPUField } from '../field/indexer';
import type { Encoder } from '../models/encoder';
import { buffer, dispatch, pipeline, readBuffer, uniform } from '../gpu';
import { halves, toHalf } from '../models/validate';
import { clampRect, samSize, type Rect } from '../../shared/geometry';
import type { ScoreGrid } from './candidates';
import { evaluate, parse, terms, type Term } from './expression';
import similarity from '../shaders/similarity.wgsl?raw';
import reference from '../shaders/reference.wgsl?raw';
import normalize from '../shaders/query-normalize.wgsl?raw';
const PATCH = 16, MASK = 256;
/** One term's 0-1 score map over the image. */
interface Layer {
    scores: Float32Array;
    grid: ScoreGrid;
    /** Absent when every cell is valid. */
    valid?: Uint8Array;
    truncated: boolean;
}
interface Region {
    cells: number[];
    peak: number;
    max: number;
    x0: number;
    y0: number;
    x1: number;
    y1: number;
}
export class Search {
    scores: GPUBuffer;
    /** Finished score maps of recent terms, so compound queries reuse them. */
    private cache = new Map<string, Layer>();
    private kernels!: GPUComputePipeline[];
    private query: GPUBuffer;
    /** The field's own cells: 16 px squares. Region queries are scored here. */
    private lattice: ScoreGrid;
    /** SAM mask resolution over the image; refined text scores live here. */
    private fine: ScoreGrid;
    /** Language feature width of the encoder that built the field. */
    private D: number;
    private constructor(private device: GPUDevice, private field: GPUField, private model: Encoder) {
        const D = this.D = model.manifest.dimensions;
        this.scores = buffer(device, field.gridWidth * field.gridHeight * 8, 'compact score grid');
        this.query = buffer(device, (D + 1) * 4, 'query vector');
        this.lattice = { width: field.gridWidth, height: field.gridHeight, cellWidth: PATCH, cellHeight: PATCH };
        const size = samSize(field.width, field.height), width = size.width / 4, height = size.height / 4;
        this.fine = { width, height, cellWidth: field.width / width, cellHeight: field.height / height };
    }
    static async create(device: GPUDevice, field: GPUField, model: Encoder) {
        const s = new Search(device, field, model);
        try {
            s.kernels = await Promise.all([pipeline(device, similarity, 'similarity', { DIMENSIONS: s.D }), pipeline(device, reference, 'reference pool', { DIMENSIONS: s.D }), pipeline(device, normalize, 'query normalization', { DIMENSIONS: s.D })]);
            return s;
        }
        catch (error) {
            s.destroy();
            throw error;
        }
    }
    /** Mean of the templated prompt embeddings, as in the zero-shot segmentation recipe. */
    private async embed(text: string) {
        const templates = this.model.manifest.query.templates, sum = new Float32Array(this.D), value = halves();
        const outputs = templates.map(() => buffer(this.device, this.D * 2, 'text embedding'));
        let truncated = false;
        try {
            for (const [i, template] of templates.entries())
                truncated = await this.model.encodeText(template.replace('{}', text), outputs[i]) || truncated;
            // One overlapped readback: buffer mapping is the slow step in the browser.
            for (const data of await Promise.all(outputs.map(b => readBuffer(this.device, b, this.D * 2)))) {
                const bits = new Uint16Array(data);
                for (let d = 0; d < this.D; d++)
                    sum[d] += value[bits[d]];
            }
        }
        finally {
            outputs.forEach(b => b.destroy());
        }
        const norm = Math.sqrt(sum.reduce((s, v) => s + v * v, 0));
        if (!(norm > 1e-12) || !Number.isFinite(norm))
            throw new Error('Query has a zero or non-finite feature vector. Try a different phrase.');
        return { vector: sum.map(v => v / norm), truncated };
    }
    /** A search expression: terms are scored one by one, then combined cell by cell. */
    async text(text: string, selection?: Rect) {
        const expression = parse(text);
        if (!expression)
            throw new Error('Enter a search phrase.');
        const layers = new Map<Term, Layer>();
        for (const term of terms(expression)) {
            if (term.type === 'selection' && !selection)
                throw new Error('"selection" refers to a box on the image. Shift-drag one first.');
            layers.set(term, term.type === 'selection' ? await this.reference(selection!) : await this.phrase(term.text));
        }
        const all = [...layers.values()], { grid, valid } = all[0];
        const scores = evaluate(expression, t => layers.get(t)!.scores, grid, .1 * Math.max(this.field.width, this.field.height));
        return { ...this.publish(scores, grid, valid), warning: all.some(l => l.truncated) ? 'Phrase truncated to 64 tokens.' : undefined };
    }
    /** The cached score map for `key`, or a new one once `load` has written the query vector. */
    private async layer(key: string, load: () => Promise<boolean>) {
        let entry = this.cache.get(key);
        this.cache.delete(key);
        entry ??= { truncated: await load(), ...await this.score() };
        this.cache.set(key, entry);
        if (this.cache.size > 24)
            this.cache.delete(this.cache.keys().next().value!);
        return entry;
    }
    private phrase(text: string) {
        return this.layer(`text ${text}`, async () => {
            const entry = await this.embed(text), q = new Float32Array(this.D + 1);
            q.set(entry.vector);
            q[this.D] = 1;
            this.device.queue.writeBuffer(this.query, 0, q);
            return entry.truncated;
        });
    }
    /** Score every cell against the query vector, relative to this image, and refine the regions. */
    private async score() {
        const cosine = await this.collect(this.dispatchScores(), this.lattice);
        cosine.gpuScores.destroy();
        // A cosine in this field only means something relative to the rest of the
        // image: score = logistic of its z-score among this image's cells.
        const { scores, valid } = cosine, { center, slope } = this.model.manifest.query.score;
        let sum = 0, squares = 0, count = 0;
        for (let i = 0; i < scores.length; i++)
            if (valid[i]) {
                sum += scores[i];
                squares += scores[i] * scores[i];
                count++;
            }
        const mean = sum / Math.max(1, count), deviation = Math.sqrt(Math.max(squares / Math.max(1, count) - mean * mean, 1e-12));
        const coarse = scores.map((s, i) => valid[i] ? 1 / (1 + Math.exp(-slope * ((s - mean) / deviation - center))) : 0);
        const refined = this.field.sam ? await this.refine(coarse, this.field.sam) : undefined;
        return refined ? { scores: refined, grid: this.fine } : { scores: coarse, grid: this.lattice, valid };
    }
    /** Field cells bilinearly resampled at the centres of the fine grid. */
    private upsample(cells: Float32Array) {
        const { width: gw, height: gh } = this.lattice, { width: fw, height: fh, cellWidth, cellHeight } = this.fine, out = new Float32Array(fw * fh);
        for (let fy = 0; fy < fh; fy++) {
            const y = Math.min(gh - 1, Math.max(0, (fy + .5) * cellHeight / PATCH - .5)), y0 = Math.floor(y), y1 = Math.min(gh - 1, y0 + 1), ty = y - y0;
            for (let fx = 0; fx < fw; fx++) {
                const x = Math.min(gw - 1, Math.max(0, (fx + .5) * cellWidth / PATCH - .5)), x0 = Math.floor(x), x1 = Math.min(gw - 1, x0 + 1), tx = x - x0;
                out[fy * fw + fx] = (cells[y0 * gw + x0] * (1 - tx) + cells[y0 * gw + x1] * tx) * (1 - ty) + (cells[y1 * gw + x0] * (1 - tx) + cells[y1 * gw + x1] * tx) * ty;
            }
        }
        return out;
    }
    /** Connected groups of cells above the threshold, strongest first. */
    private regions(coarse: Float32Array, threshold: number) {
        const { width: gw, height: gh } = this.lattice, seen = new Uint8Array(coarse.length), result: Region[] = [];
        for (let seed = 0; seed < coarse.length; seed++) {
            if (seen[seed] || !(coarse[seed] > threshold))
                continue;
            const r: Region = { cells: [seed], peak: seed, max: coarse[seed], x0: gw, y0: gh, x1: 0, y1: 0 };
            seen[seed] = 1;
            for (let head = 0; head < r.cells.length; head++) {
                const i = r.cells[head], x = i % gw, y = Math.floor(i / gw);
                if (coarse[i] > r.max) {
                    r.max = coarse[i];
                    r.peak = i;
                }
                r.x0 = Math.min(r.x0, x);
                r.y0 = Math.min(r.y0, y);
                r.x1 = Math.max(r.x1, x + 1);
                r.y1 = Math.max(r.y1, y + 1);
                for (let dy = -1; dy <= 1; dy++)
                    for (let dx = -1; dx <= 1; dx++) {
                        const nx = x + dx, ny = y + dy, n = ny * gw + nx;
                        if (nx < 0 || nx >= gw || ny < 0 || ny >= gh || seen[n] || !(coarse[n] > threshold))
                            continue;
                        seen[n] = 1;
                        r.cells.push(n);
                    }
            }
            result.push(r);
        }
        return result;
    }
    /**
     * RADSeg+ refinement: each coarse region prompts the SAM mask decoder with its
     * peak, its box and the coarse map. A mask SAM is confident in replaces the
     * region; its edge sits at score 0.5 and its inside rises to the region's peak.
     */
    private async refine(coarse: Float32Array, embedding: GPUBuffer) {
        const { threshold, maskScale, iou, minimumCells, maximumRegions } = this.model.manifest.sam;
        const { width: W, height: H } = this.field, { width: fw, height: fh } = this.fine, gw = this.lattice.width;
        const kept = this.regions(coarse, threshold).filter(r => r.cells.length >= minimumCells).sort((a, b) => b.max - a.max).slice(0, maximumRegions);
        const smooth = this.upsample(coarse);
        if (!kept.length)
            return smooth;
        const prompt = new Uint16Array(MASK * MASK);
        for (let fy = 0; fy < fh; fy++)
            for (let fx = 0; fx < fw; fx++) {
                const v = smooth[fy * fw + fx];
                prompt[fy * MASK + fx] = v > threshold ? toHalf(maskScale * v) : 0;
            }
        const mask = buffer(this.device, prompt.byteLength, 'coarse mask prompt');
        const outputs = kept.map(() => ({ logits: buffer(this.device, MASK * MASK * 2, 'mask logits'), iou: buffer(this.device, 4, 'mask quality') }));
        try {
            this.device.queue.writeBuffer(mask, 0, prompt);
            const size = samSize(W, H), sx = size.width / W, sy = size.height / H;
            for (const [k, r] of kept.entries()) {
                const px = Math.min(W, (r.peak % gw + .5) * PATCH), py = Math.min(H, (Math.floor(r.peak / gw) + .5) * PATCH);
                const points = new Float32Array([px * sx, py * sy, r.x0 * PATCH * sx, r.y0 * PATCH * sy, Math.min(W, r.x1 * PATCH) * sx, Math.min(H, r.y1 * PATCH) * sy]);
                await this.model.run('sam_decoder', { image_embeddings: embedding, point_coords: points, mask_input: mask }, { low_res_logits: outputs[k].logits, iou: outputs[k].iou });
            }
            const data = await Promise.all(outputs.flatMap(o => [readBuffer(this.device, o.logits, MASK * MASK * 2), readBuffer(this.device, o.iou, 4)]));
            const value = halves(), accepted = kept.map((_, k) => value[new Uint16Array(data[k * 2 + 1])[0]] > iou);
            const residual = Float32Array.from(coarse);
            kept.forEach((r, k) => { if (accepted[k])
                for (const cell of r.cells)
                    residual[cell] = 0; });
            const out = this.upsample(residual);
            kept.forEach((r, k) => {
                if (!accepted[k])
                    return;
                const bits = new Uint16Array(data[k * 2]);
                for (let fy = 0; fy < fh; fy++)
                    for (let fx = 0; fx < fw; fx++) {
                        const logit = value[bits[fy * MASK + fx]], inside = 1 / (1 + Math.exp(-logit));
                        const score = logit > 0 ? .5 + (r.max - .5) * (2 * inside - 1) : inside;
                        if (score > out[fy * fw + fx])
                            out[fy * fw + fx] = score;
                    }
            });
            return out;
        }
        finally {
            mask.destroy();
            outputs.forEach(o => { o.logits.destroy(); o.iou.destroy(); });
        }
    }
    /** Upload a finished score grid for the renderer. */
    private publish(scores: Float32Array, grid: ScoreGrid, validity?: Uint8Array) {
        const valid = validity ?? new Uint8Array(scores.length).fill(1), interleaved = new Float32Array(scores.length * 2);
        let min = Infinity, max = -Infinity;
        for (let i = 0; i < scores.length; i++) {
            interleaved[i * 2] = scores[i];
            interleaved[i * 2 + 1] = valid[i];
            if (valid[i]) {
                if (!Number.isFinite(scores[i]))
                    throw new Error('Scoring produced a non-finite value.');
                min = Math.min(min, scores[i]);
                max = Math.max(max, scores[i]);
            }
        }
        const gpuScores = buffer(this.device, interleaved.byteLength, 'pending score grid');
        this.device.queue.writeBuffer(gpuScores, 0, interleaved);
        return { scores, valid, gpuScores, grid, range: [min, max] as [number, number] };
    }
    async region(rect: Rect) {
        const { scores, grid, valid } = await this.reference(rect);
        return this.publish(scores, grid, valid);
    }
    /** Similarity to the mean feature of the field cells under a box. */
    private reference(rect: Rect) {
        const r = clampRect(rect, this.field.width, this.field.height);
        if (r.x0 === r.x1 || r.y0 === r.y1)
            throw new Error('Draw a rectangle over part of the image.');
        return this.layer(`box ${r.x0} ${r.y0} ${r.x1} ${r.y1}`, async () => {
            this.device.queue.writeBuffer(this.query, 0, new Float32Array(this.D + 1));
            for (const c of this.field.chunks) {
                if ((c.x + c.width) * PATCH <= r.x0 || c.x * PATCH >= r.x1 || (c.y + c.height) * PATCH <= r.y0 || c.y * PATCH >= r.y1)
                    continue;
                const u = uniform(this.device, [c.x, c.y, c.width, c.height, r.x0, r.y0, r.x1, r.y1, this.field.width, this.field.height, 0, 0], true);
                const e = this.device.createCommandEncoder();
                dispatch(this.device, e, this.kernels[1], [c.features, c.valid, this.query, u], this.D / 128);
                this.device.queue.submit([e.finish()]);
                u.destroy();
            }
            // Region queries pool on the GPU, so the vector is normalized and checked there.
            const e = this.device.createCommandEncoder();
            dispatch(this.device, e, this.kernels[2], [this.query], 1);
            this.device.queue.submit([e.finish()]);
            const validQuery = new Float32Array(await readBuffer(this.device, this.query, 4, this.D * 4))[0];
            if (validQuery !== 1)
                throw new Error('Query has a zero or non-finite feature vector. Try a different reference region.');
            return false;
        });
    }
    private dispatchScores() {
        const gpuScores = buffer(this.device, this.field.gridWidth * this.field.gridHeight * 8, 'pending score grid');
        for (const c of this.field.chunks) {
            const u = uniform(this.device, [c.x, c.y, c.width, c.height, this.field.gridWidth, this.field.gridHeight, 0, 0]);
            const command = this.device.createCommandEncoder();
            dispatch(this.device, command, this.kernels[0], [c.features, this.query, c.valid, gpuScores, u], c.width * c.height);
            this.device.queue.submit([command.finish()]);
            u.destroy();
        }
        return gpuScores;
    }
    private async collect(gpuScores: GPUBuffer, grid: ScoreGrid) {
        try {
            const interleaved = new Float32Array(await readBuffer(this.device, gpuScores));
            const scores = new Float32Array(interleaved.length / 2), valid = new Uint8Array(scores.length);
            let min = Infinity, max = -Infinity;
            for (let i = 0; i < scores.length; i++) {
                scores[i] = interleaved[i * 2];
                valid[i] = interleaved[i * 2 + 1];
                if (valid[i]) {
                    if (!Number.isFinite(scores[i]))
                        throw new Error('GPU returned a non-finite similarity.');
                    min = Math.min(min, scores[i]);
                    max = Math.max(max, scores[i]);
                }
            }
            return { scores, valid, gpuScores, grid, range: [min, max] as [number, number] };
        }
        catch (error) {
            gpuScores.destroy();
            throw error;
        }
    }
    commit(scores: GPUBuffer) { this.scores.destroy(); this.scores = scores; }
    destroy() { this.scores.destroy(); this.query.destroy(); this.cache.clear(); }
}
