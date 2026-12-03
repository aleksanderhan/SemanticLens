import { buffer, readBuffer } from '../gpu';
import { artifact, GRAPHS, type GraphKind } from './manifest';
import type { Encoder, Feed } from './encoder';
export function half(bits: number) {
    const sign = bits & 0x8000 ? -1 : 1, exp = (bits >>> 10) & 31, mantissa = bits & 1023;
    return sign * (exp === 0 ? mantissa * 2 ** -24 : exp === 31 ? (mantissa ? NaN : Infinity) : (1 + mantissa / 1024) * 2 ** (exp - 15));
}
let table: Float32Array | undefined;
/** FP16 bit pattern to value, for bulk decoding of GPU readbacks. */
export function halves() {
    return table ??= Float32Array.from({ length: 65536 }, (_, bits) => half(bits));
}
/** Row-wise cosine and absolute error of a browser result against the exporter's PyTorch result. */
function compare(kind: string, actual: ArrayBuffer, expected: ArrayBuffer, width: number, batch: number) {
    const a = new Uint16Array(actual), b = new Uint16Array(expected), value = halves();
    if (a.length !== b.length * batch)
        throw new Error(`Model gate: ${kind} output size does not match the FP16 contract.`);
    let worst = 1, maxError = 0, scale = 1;
    for (let start = 0; start < a.length; start += width) {
        let dot = 0, na = 0, nb = 0;
        for (let d = 0; d < width; d++) {
            const x = value[a[start + d]], y = value[b[(start + d) % b.length]];
            if (!Number.isFinite(x) || !Number.isFinite(y))
                throw new Error(`Model gate: the ${kind} graph produced non-finite FP16 values.`);
            dot += x * y;
            na += x * x;
            nb += y * y;
            maxError = Math.max(maxError, Math.abs(x - y));
            scale = Math.max(scale, Math.abs(y));
        }
        if (width > 1 && nb > 1e-12)
            worst = Math.min(worst, dot / Math.sqrt(na * nb));
    }
    if (!Number.isFinite(worst) || worst < .995 || maxError > .03 * scale)
        throw new Error(`Model gate: browser/export parity failed for ${kind} (minimum cosine ${worst.toFixed(5)}, max error ${maxError.toFixed(5)} of ${scale.toFixed(2)}). Fix the FP16 graph/runtime integration.`);
}
/** One-time export parity and shared-device I/O gate for every graph; not image indexing. */
export async function validateModel(device: GPUDevice, model: Encoder, maxBatch: number, progress: (message: string) => void, cancelled: () => boolean) {
    const manifest = model.manifest;
    for (const kind of GRAPHS as GraphKind[]) {
        const spec = manifest.graphs[kind], batches = kind === 'vision' ? maxBatch : 1;
        const inputs = await Promise.all(Object.entries(spec.inputs).map(async ([name, i]) => ({ name, ...i, data: await artifact(manifest, i.fixture, progress) })));
        const outputs = await Promise.all(Object.entries(spec.outputs).map(async ([name, o]) => ({ name, ...o, data: await artifact(manifest, o.fixture, progress) })));
        for (const t of [...inputs.map(i => ({ ...i, bytes: i.type === 'float32' ? 4 : 2 })), ...outputs.map(o => ({ ...o, bytes: 2 }))])
            if (t.data.byteLength !== t.shape.reduce((a, b) => a * b, 1) * t.bytes)
                throw new Error('Model gate: malformed export parity fixtures.');
        for (let batch = 1; batch <= batches; batch++) {
            if (cancelled())
                throw new DOMException('Model validation cancelled', 'AbortError');
            progress(`Checking FP16 ${kind.replace('_', ' ')} parity and GPU I/O${batches > 1 ? ` · batch ${batch}/${batches}` : ''}`);
            const made: GPUBuffer[] = [], feeds: Record<string, Feed> = {}, fetches: Record<string, GPUBuffer> = {};
            try {
                for (const i of inputs) {
                    if (i.type === 'float32') {
                        feeds[i.name] = new Float32Array(i.data);
                        continue;
                    }
                    const b = buffer(device, i.data.byteLength * batch, 'gate input');
                    made.push(feeds[i.name] = b);
                    for (let k = 0; k < batch; k++)
                        device.queue.writeBuffer(b, k * i.data.byteLength, i.data);
                }
                for (const o of outputs)
                    made.push(fetches[o.name] = buffer(device, o.data.byteLength * batch, 'gate output'));
                await model.run(kind, feeds, fetches, batches > 1 ? batch : undefined);
                for (const o of outputs)
                    compare(kind, (await readBuffer(device, fetches[o.name], Math.ceil(o.data.byteLength * batch / 4) * 4)).slice(0, o.data.byteLength * batch), o.data, o.shape.at(-1)!, batch);
            }
            finally {
                made.forEach(b => b.destroy());
            }
        }
    }
    if (cancelled())
        throw new DOMException('Model validation cancelled', 'AbortError');
    progress('Checking the official tokenizer');
    await model.tokenizerReady();
}
const single = new Float32Array(1), singleBits = new Uint32Array(single.buffer);
/** Nearest FP16 bit pattern of a finite number. */
export function toHalf(value: number) {
    single[0] = value;
    const x = singleBits[0], sign = (x >>> 16) & 0x8000, exponent = ((x >>> 23) & 0xff) - 112, mantissa = x & 0x7fffff;
    if (exponent >= 31)
        return sign | 0x7c00;
    if (exponent <= 0)
        return exponent < -10 ? sign : sign | (((mantissa | 0x800000) >>> (1 - exponent)) + 0x1000 >>> 13);
    return (sign | (exponent << 10) | (mantissa >>> 13)) + (mantissa & 0x1000 ? 1 : 0);
}
