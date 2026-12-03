import { artifact, tableRows, type GraphKind, type Manifest } from './manifest';
import type { Encoder, Feed } from './encoder';
import { SITE_BASE } from '../../shared/config';
export interface DeviceTensor {
    gpuBuffer: GPUBuffer;
    dims: readonly number[];
    type: string;
    location: string;
    dispose(): void;
}
interface Session {
    run(feeds: Record<string, unknown>, fetches: Record<string, DeviceTensor>): Promise<Record<string, DeviceTensor>>;
    release(): Promise<void>;
    inputNames: readonly string[];
    outputNames: readonly string[];
}
interface Runtime {
    env: {
        wasm: {
            wasmPaths: string;
            numThreads: number;
            proxy: boolean;
        };
        webgpu: {
            device: GPUDevice;
            powerPreference?: 'high-performance' | 'low-power';
        };
    };
    Tensor: {
        new (type: string, data: Float32Array, dims: number[]): unknown;
        fromGpuBuffer(buffer: GPUBuffer, options: {
            dataType: string;
            dims: number[];
        }): DeviceTensor;
    };
    InferenceSession: {
        create(bytes: Uint8Array, options: Record<string, unknown>): Promise<Session>;
    };
}
interface Tokenized {
    input_ids: number[];
}
interface Tokenizer {
    (text: string, options: Record<string, unknown>): Tokenized;
}
export class RuntimeMissing extends Error { }
let loading: Promise<Runtime> | undefined, anchor: Promise<Session> | undefined;
export function loadRuntime(): Promise<Runtime> {
    return loading ??= (async () => {
        // Vite adds ?import to unresolved root-relative imports, even with
        // @vite-ignore. An absolute same-origin URL stays a static public asset.
        const url = new URL(`${SITE_BASE}vendor/ort/ort.webgpu.min.mjs`, location.origin).href;
        let runtime: Runtime;
        try {
            runtime = await import(/* @vite-ignore */ url) as Runtime;
        }
        catch {
            loading = undefined;
            throw new RuntimeMissing('Browser inference runtime is missing. Run npm run setup:runtime, then reload.');
        }
        runtime.env.wasm.wasmPaths = new URL(`${SITE_BASE}vendor/ort/`, location.origin).href;
        runtime.env.wasm.numThreads = 1;
        runtime.env.wasm.proxy = false;
        runtime.env.webgpu.powerPreference = 'high-performance';
        return runtime;
    })();
}
// A one-node Identity graph. Creating a session is the only way to make the
// pinned runtime create its GPU device.
const DEVICE_GRAPH = 'CAkSDHNlbWFudGljbGVuczo8ChAKAXgSAXkiCElkZW50aXR5EgZkZXZpY2VaDwoBeBIKCggIARIECgIIAWIPCgF5EgoKCAgBEgQKAggBQgQKABAS';
/**
 * The single GPU device, created by the inference runtime and shared with the
 * renderer and field. onnxruntime-web 1.23.2 cannot run on a device handed to
 * it: it imports that device into a WebGPU instance without timed waits, and
 * every run fails with "Failed to wait for the operation". The anchor session
 * is never run or released; it keeps the device alive between model sessions.
 */
export async function runtimeDevice(): Promise<GPUDevice> {
    const ort = await loadRuntime();
    await (anchor ??= ort.InferenceSession.create(Uint8Array.from(atob(DEVICE_GRAPH), c => c.charCodeAt(0)), { executionProviders: ['webgpu'] }));
    return ort.env.webgpu.device;
}
/** SigLIP 2 canonical text: no ASCII punctuation, lowercase, single spaces. */
export function canonicalize(text: string) {
    return text.replaceAll('_', ' ').replace(/[!-\/:-@\[-`{-~]/g, '').toLowerCase().split(/\s+/).filter(Boolean).join(' ');
}
/** The five RADSeg graphs on the shared WebGPU device; CPU fallback is disabled. */
export class Model implements Encoder {
    private runtime?: Runtime;
    private sessions = new Map<GraphKind, Promise<Session>>();
    private weights = new Map<string, Promise<ArrayBuffer>>();
    private tokenizer?: Promise<Tokenizer>;
    private rows = new Map<number, Uint16Array>();
    private tokens?: GPUBuffer;
    constructor(private device: GPUDevice, readonly manifest: Manifest, private progress: (message: string) => void) { }
    async dispose() {
        for (const session of this.sessions.values())
            await (await session.catch(() => undefined))?.release();
        this.sessions.clear();
        this.tokens?.destroy();
    }
    private session(kind: GraphKind) {
        let pending = this.sessions.get(kind);
        if (!pending) {
            pending = this.create(kind);
            this.sessions.set(kind, pending);
            pending.catch(() => this.sessions.delete(kind));
        }
        return pending;
    }
    private async create(kind: GraphKind) {
        const ort = this.runtime ??= await loadRuntime(), spec = this.manifest.graphs[kind];
        const bytes = await artifact(this.manifest, spec.path, this.progress);
        let externalData: { path: string; data: Uint8Array }[] | undefined;
        if (spec.externalData) {
            const path = `onnx/${spec.externalData}`;
            let data = this.weights.get(path);
            if (!data)
                this.weights.set(path, data = artifact(this.manifest, path, this.progress));
            externalData = [{ path: spec.externalData, data: new Uint8Array(await data) }];
        }
        this.progress(`Initializing ${kind.replace('_', ' ')} model on WebGPU · CPU fallback disabled`);
        const session = await ort.InferenceSession.create(new Uint8Array(bytes), {
            executionProviders: ['webgpu'], externalData,
            preferredOutputLocation: 'gpu-buffer', graphOptimizationLevel: 'all',
            extra: { session: { disable_cpu_ep_fallback: '1' } }
        });
        if (ort.env.webgpu.device !== this.device) {
            await session.release();
            throw new Error('ORT did not retain the shared GPU device.');
        }
        const inputs = Object.keys(spec.inputs), outputs = Object.keys(spec.outputs);
        if (session.inputNames.length !== inputs.length || !inputs.every(n => session.inputNames.includes(n)) || session.outputNames.length !== outputs.length || !outputs.every(n => session.outputNames.includes(n))) {
            await session.release();
            throw new Error(`The ${kind} graph does not match the exported tensor contract.`);
        }
        return session;
    }
    /** Create the image-side sessions; the shared weight file is read once. */
    async visionReady() {
        await this.session('vision');
        await this.session('sam_vision');
        await this.session('head');
        this.weights.clear();
    }
    /**
     * Run one graph. FP16 tensors live in GPU buffers; FP32 inputs are small
     * CPU arrays. `batch` replaces the leading dimension of every tensor.
     */
    async run(kind: GraphKind, feeds: Record<string, Feed>, outputs: Record<string, GPUBuffer>, batch?: number) {
        const session = await this.session(kind), ort = this.runtime!, spec = this.manifest.graphs[kind];
        const dims = (shape: number[]) => batch === undefined ? shape : [batch, ...shape.slice(1)];
        const made: DeviceTensor[] = [], inputs: Record<string, unknown> = {}, fetches: Record<string, DeviceTensor> = {};
        try {
            for (const [name, input] of Object.entries(spec.inputs)) {
                const feed = feeds[name];
                if (feed instanceof Float32Array)
                    inputs[name] = new ort.Tensor('float32', feed, dims(input.shape));
                else
                    made.push(inputs[name] = ort.Tensor.fromGpuBuffer(feed, { dataType: 'float16', dims: dims(input.shape) }));
            }
            for (const [name, output] of Object.entries(spec.outputs))
                made.push(fetches[name] = ort.Tensor.fromGpuBuffer(outputs[name], { dataType: 'float16', dims: dims(output.shape) }));
            const result = await session.run(inputs, fetches);
            for (const [name, output] of Object.entries(spec.outputs))
                if (result[name].gpuBuffer !== outputs[name] || result[name].type !== 'float16' || result[name].dims.join(',') !== dims(output.shape).join(','))
                    throw new Error(`The ${kind} output failed the GPU-buffer/FP16 interoperability check.`);
        }
        finally {
            made.forEach(t => t.dispose());
        }
    }
    tokenizerReady() {
        return this.tokenizer ??= (async () => {
            const url = new URL(`${SITE_BASE}vendor/transformers/transformers.min.js`, location.origin).href;
            const lib = await import(/* @vite-ignore */ url) as {
                PreTrainedTokenizer: new (a: unknown, b: unknown) => Tokenizer;
            };
            const json = async (path: string) => JSON.parse(new TextDecoder().decode(await artifact(this.manifest, path, this.progress)));
            const tokenizer = new lib.PreTrainedTokenizer(await json('tokenizer.json'), await json('tokenizer_config.json'));
            for (const fixture of await json('tokenizer_fixtures.json') as { text: string; input_ids: number[] }[])
                if (this.tokenize(tokenizer, fixture.text).ids.join(',') !== fixture.input_ids.join(','))
                    throw new Error('Browser tokenizer does not match the pinned official tokenizer. Model setup needs repair.');
            return tokenizer;
        })().catch(error => { this.tokenizer = undefined; throw error; });
    }
    private tokenize(tokenizer: Tokenizer, text: string) {
        const phrase = canonicalize(text), length = this.manifest.sequenceLength;
        // Pad and truncate here: the official tokenizer keeps the end-of-sequence
        // token when it truncates, Transformers.js cuts it off.
        const { padId, eosId, addSpecialTokens } = this.manifest.tokenizer;
        const full = tokenizer(phrase, { add_special_tokens: addSpecialTokens, return_tensor: false, return_token_type_ids: false, truncation: false, padding: false }).input_ids;
        const ids = full.length > length ? [...full.slice(0, length - 1), eosId] : [...full, ...new Array<number>(length - full.length).fill(padId)];
        return { ids, truncated: full.length > length };
    }
    /** Unit text feature for one prompt, written to `output`; true if the prompt was truncated. */
    async encodeText(text: string, output: GPUBuffer): Promise<boolean> {
        const { ids, truncated } = this.tokenize(await this.tokenizerReady(), text), width = this.manifest.tokenizer.width;
        const rows = await tableRows(this.manifest, ids, this.rows), embeddings = new Uint16Array(ids.length * width);
        ids.forEach((id, i) => embeddings.set(rows.get(id)!, i * width));
        this.tokens ??= this.device.createBuffer({ size: embeddings.byteLength, usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST | GPUBufferUsage.COPY_SRC, label: 'token embeddings' });
        this.device.queue.writeBuffer(this.tokens, 0, embeddings);
        await this.run('text', { token_embeddings: this.tokens }, { text_embeddings: output });
        return truncated;
    }
}
