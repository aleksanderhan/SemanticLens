import shader from '../shaders/overlay.wgsl?raw';
import { buffer } from '../gpu';
import type { Camera, Rect } from '../../shared/geometry';
import type { Candidate, Overlay } from '../../shared/protocol';
import type { ScoreGrid } from '../search/candidates';
export class Renderer {
    private context: GPUCanvasContext;
    private pipeline!: GPURenderPipeline;
    private sampler: GPUSampler;
    private uniforms: GPUBuffer;
    private boxes: GPUBuffer;
    private dummy: GPUBuffer;
    private boxCount = 0;
    private texture?: GPUTexture;
    private scores?: GPUBuffer;
    private width = 1;
    private height = 1;
    private grid: ScoreGrid = { width: 1, height: 1, cellWidth: 1, cellHeight: 1 };
    camera: Camera = { x: 0, y: 0, scale: 1 };
    overlay: Overlay = { threshold: .2, opacity: .55, mode: 'heatmap' };
    selected: Rect = { x0: 0, y0: 0, x1: 0, y1: 0 };
    private constructor(private device: GPUDevice, private canvas: OffscreenCanvas) {
        const context = canvas.getContext('webgpu');
        if (!context)
            throw new Error('WebGPU OffscreenCanvas is unavailable in this browser.');
        this.context = context;
        context.configure({ device, format: navigator.gpu.getPreferredCanvasFormat(), alphaMode: 'opaque' });
        this.uniforms = buffer(device, 96, 'viewer uniforms', GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST);
        this.boxes = buffer(device, 16);
        this.dummy = buffer(device, 8);
        this.sampler = device.createSampler({ magFilter: 'linear', minFilter: 'linear' });
    }
    static async create(device: GPUDevice, canvas: OffscreenCanvas) {
        const r = new Renderer(device, canvas), module = device.createShaderModule({ code: shader });
        const errors = (await module.getCompilationInfo()).messages.filter(m => m.type === 'error');
        if (errors.length)
            throw new Error(errors.map(e => e.message).join('; '));
        r.pipeline = await device.createRenderPipelineAsync({ layout: 'auto', vertex: { module, entryPoint: 'vertex' }, fragment: { module, entryPoint: 'fragment', targets: [{ format: navigator.gpu.getPreferredCanvasFormat() }] }, primitive: { topology: 'triangle-list' } });
        return r;
    }
    resize(width: number, height: number, dpr: number) { this.canvas.width = Math.max(1, Math.round(width * dpr)); this.canvas.height = Math.max(1, Math.round(height * dpr)); this.draw(dpr); }
    setImage(texture: GPUTexture, width: number, height: number) { this.texture = texture; this.width = width; this.height = height; this.scores = undefined; this.selected = { x0: 0, y0: 0, x1: 0, y1: 0 }; this.setCandidates([]); }
    clear() { this.texture = undefined; this.scores = undefined; this.draw(); }
    setScores(scores: GPUBuffer, grid: ScoreGrid) { this.scores = scores; this.grid = grid; }
    setCandidates(candidates: Candidate[]) {
        this.boxes.destroy();
        this.boxes = buffer(this.device, Math.max(16, candidates.length * 16));
        this.boxCount = candidates.length;
        if (candidates.length)
            this.device.queue.writeBuffer(this.boxes, 0, new Float32Array(candidates.flatMap(c => [c.box.x0, c.box.y0, c.box.x1, c.box.y1])));
    }
    private dpr = 1;
    draw(dpr = this.dpr) {
        this.dpr = dpr;
        const e = this.device.createCommandEncoder();
        const pass = e.beginRenderPass({ colorAttachments: [{ view: this.context.getCurrentTexture().createView(), clearValue: [.055, .067, .075, 1], loadOp: 'clear', storeOp: 'store' }] });
        if (this.texture) {
            const s = this.selected;
            this.device.queue.writeBuffer(this.uniforms, 0, new Float32Array([
                this.canvas.width, this.canvas.height, 0, 0, this.camera.x, this.camera.y, this.camera.scale * dpr, this.scores ? 1 : 0,
                this.width, this.height, this.grid.width, this.grid.height, this.overlay.threshold, this.overlay.opacity, ['heatmap', 'isolate', 'outline'].indexOf(this.overlay.mode), this.boxCount,
                s.x0, s.y0, s.x1, s.y1, this.grid.cellWidth, this.grid.cellHeight, 0, 0
            ]));
            const group = this.device.createBindGroup({ layout: this.pipeline.getBindGroupLayout(0), entries: [
                    { binding: 0, resource: this.texture.createView() }, { binding: 1, resource: this.sampler },
                    { binding: 2, resource: { buffer: this.scores || this.dummy } }, { binding: 3, resource: { buffer: this.uniforms } }, { binding: 4, resource: { buffer: this.boxes } }
                ] });
            pass.setPipeline(this.pipeline);
            pass.setBindGroup(0, group);
            pass.draw(3);
        }
        pass.end();
        this.device.queue.submit([e.finish()]);
    }
}
