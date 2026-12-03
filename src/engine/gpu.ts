import { RuntimeMissing, runtimeDevice } from './models/radseg';
export async function createGPU() {
    if (!navigator.gpu)
        throw new Error('WebGPU is unavailable. Open localhost in a recent Chromium browser with hardware acceleration enabled.');
    const adapter = await navigator.gpu.requestAdapter({ powerPreference: 'high-performance', forceFallbackAdapter: false });
    if (!adapter || adapter.isFallbackAdapter || adapter.info.isFallbackAdapter || /swiftshader|llvmpipe|software/i.test(JSON.stringify(adapter.info)))
        throw new Error('A hardware WebGPU adapter is required. Software adapters are not supported.');
    if (!adapter.features.has('shader-f16'))
        throw new Error('This GPU does not expose shader-f16. FP16 is required.');
    // The inference runtime must create the device it runs on (see
    // runtimeDevice). Without the runtime only the viewer works, on our own device.
    let device: GPUDevice;
    try {
        device = await runtimeDevice();
    }
    catch (e) {
        if (!(e instanceof RuntimeMissing))
            throw e;
        device = await adapter.requestDevice({ requiredFeatures: ['shader-f16'], requiredLimits: {
                maxTextureDimension2D: Math.min(8192, adapter.limits.maxTextureDimension2D),
                maxStorageBufferBindingSize: Math.min(128 * 1024 ** 2, adapter.limits.maxStorageBufferBindingSize),
                maxBufferSize: Math.min(256 * 1024 ** 2, adapter.limits.maxBufferSize),
                maxComputeWorkgroupStorageSize: Math.min(32768, adapter.limits.maxComputeWorkgroupStorageSize)
            } });
    }
    const info = (device as GPUDevice & { adapterInfo?: typeof adapter.info }).adapterInfo;
    if (info && (info.isFallbackAdapter || /swiftshader|llvmpipe|software/i.test(JSON.stringify(info))))
        throw new Error('A hardware WebGPU adapter is required. Software adapters are not supported.');
    if (!device.features.has('shader-f16'))
        throw new Error('The inference runtime created a GPU device without shader-f16. FP16 is required.');
    if (device.limits.maxStorageBufferBindingSize < 64 * 64 * 2048 * 2)
        throw new Error('GPU storage binding limit is too small for a field chunk.');
    return { device, adapter: [adapter.info.vendor, adapter.info.architecture, adapter.info.description].filter(Boolean).join(' · ') || 'Hardware WebGPU' };
}
export function buffer(device: GPUDevice, size: number, label = 'field', usage = GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST | GPUBufferUsage.COPY_SRC) {
    return device.createBuffer({ size: Math.max(4, Math.ceil(size / 4) * 4), usage, label });
}
export function uniform(device: GPUDevice, values: number[], floats = false) {
    const data = floats ? new Float32Array(values) : new Uint32Array(values);
    const b = buffer(device, Math.ceil(data.byteLength / 16) * 16, 'parameters', GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST);
    device.queue.writeBuffer(b, 0, data);
    return b;
}
/** Compile a compute shader; `constants` replace the values of its `const NAME=…u;` declarations. */
export async function pipeline(device: GPUDevice, code: string, label: string, constants: Record<string, number> = {}) {
    for (const [name, value] of Object.entries(constants)) {
        const declaration = new RegExp(`const ${name}=\\d+u;`);
        if (!declaration.test(code) || !Number.isInteger(value) || value < 1)
            throw new Error(`${label}: shader constant ${name} cannot be set.`);
        code = code.replace(declaration, `const ${name}=${value}u;`);
    }
    const module = device.createShaderModule({ code, label });
    const errors = (await module.getCompilationInfo()).messages.filter(m => m.type === 'error');
    if (errors.length)
        throw new Error(`${label}: ${errors.map(e => `${e.lineNum}: ${e.message}`).join('; ')}`);
    return device.createComputePipelineAsync({ layout: 'auto', compute: { module, entryPoint: 'main' } });
}
export function dispatch(device: GPUDevice, encoder: GPUCommandEncoder, p: GPUComputePipeline, resources: (GPUBuffer | GPUTextureView | GPUSampler)[], x: number, y = 1, z = 1) {
    const group = device.createBindGroup({ layout: p.getBindGroupLayout(0), entries: resources.map((r, binding) => ({ binding, resource: 'mapAsync' in r ? { buffer: r as GPUBuffer } : r })) });
    const pass = encoder.beginComputePass();
    pass.setPipeline(p);
    pass.setBindGroup(0, group);
    pass.dispatchWorkgroups(x, y, z);
    pass.end();
}
export async function readBuffer(device: GPUDevice, source: GPUBuffer, size = source.size, offset = 0): Promise<ArrayBuffer> {
    const stage = buffer(device, size, 'bounded readback', GPUBufferUsage.COPY_DST | GPUBufferUsage.MAP_READ);
    try {
        const e = device.createCommandEncoder();
        e.copyBufferToBuffer(source, offset, stage, 0, size);
        device.queue.submit([e.finish()]);
        await stage.mapAsync(GPUMapMode.READ);
        const data = stage.getMappedRange().slice(0);
        stage.unmap();
        return data;
    }
    finally {
        stage.destroy();
    }
}
