// Narrow structural WebGPU declarations used by this prototype; no runtime shim.
type GPUFlags = number;
type GPUTextureFormat = 'rgba8unorm' | 'bgra8unorm' | 'r32float';
interface GPUBuffer {
    readonly size: number;
    destroy(): void;
    mapAsync(mode: number): Promise<void>;
    getMappedRange(): ArrayBuffer;
    unmap(): void;
}
interface GPUTexture {
    createView(): GPUTextureView;
    destroy(): void;
}
interface GPUTextureView {
}
interface GPUSampler {
}
interface GPUBindGroup {
}
interface GPUBindGroupLayout {
}
interface GPUShaderModule {
    getCompilationInfo(): Promise<{
        messages: {
            type: string;
            message: string;
            lineNum: number;
        }[];
    }>;
}
interface GPUComputePipeline {
    getBindGroupLayout(index: number): GPUBindGroupLayout;
}
interface GPURenderPipeline {
    getBindGroupLayout(index: number): GPUBindGroupLayout;
}
interface GPUComputePassEncoder {
    setPipeline(p: GPUComputePipeline): void;
    setBindGroup(i: number, b: GPUBindGroup): void;
    dispatchWorkgroups(x: number, y?: number, z?: number): void;
    end(): void;
}
interface GPURenderPassEncoder {
    setPipeline(p: GPURenderPipeline): void;
    setBindGroup(i: number, b: GPUBindGroup): void;
    draw(n: number): void;
    end(): void;
}
interface GPUCommandBuffer {
}
interface GPUCommandEncoder {
    beginComputePass(): GPUComputePassEncoder;
    beginRenderPass(d: {
        colorAttachments: {
            view: GPUTextureView;
            clearValue: number[];
            loadOp: string;
            storeOp: string;
        }[];
    }): GPURenderPassEncoder;
    copyBufferToBuffer(a: GPUBuffer, ao: number, b: GPUBuffer, bo: number, size: number): void;
    finish(): GPUCommandBuffer;
}
interface GPUQueue {
    writeBuffer(b: GPUBuffer, offset: number, data: ArrayBuffer | ArrayBufferView): void;
    submit(c: GPUCommandBuffer[]): void;
    onSubmittedWorkDone(): Promise<void>;
    copyExternalImageToTexture(source: {
        source: ImageBitmap;
    }, dest: {
        texture: GPUTexture;
        premultipliedAlpha: boolean;
        colorSpace: string;
    }, size: number[]): void;
}
interface GPULimits {
    maxTextureDimension2D: number;
    maxStorageBufferBindingSize: number;
    maxBufferSize: number;
    maxComputeWorkgroupStorageSize: number;
}
interface GPUDevice {
    readonly queue: GPUQueue;
    readonly limits: GPULimits;
    readonly lost: Promise<{
        message: string;
    }>;
    readonly features: Set<string>;
    addEventListener(type: string, callback: (event: {
        error: {
            message: string;
        };
    }) => void): void;
    createBuffer(d: {
        size: number;
        usage: number;
        label?: string;
    }): GPUBuffer;
    createTexture(d: {
        size: number[];
        format: GPUTextureFormat;
        usage: number;
    }): GPUTexture;
    createSampler(d: {
        magFilter: string;
        minFilter: string;
    }): GPUSampler;
    createShaderModule(d: {
        code: string;
        label?: string;
    }): GPUShaderModule;
    createComputePipelineAsync(d: {
        layout: 'auto';
        compute: {
            module: GPUShaderModule;
            entryPoint: string;
        };
    }): Promise<GPUComputePipeline>;
    createRenderPipelineAsync(d: {
        layout: 'auto';
        vertex: {
            module: GPUShaderModule;
            entryPoint: string;
        };
        fragment: {
            module: GPUShaderModule;
            entryPoint: string;
            targets: {
                format: GPUTextureFormat;
            }[];
        };
        primitive: {
            topology: string;
        };
    }): Promise<GPURenderPipeline>;
    createBindGroup(d: {
        layout: GPUBindGroupLayout;
        entries: {
            binding: number;
            resource: GPUTextureView | GPUSampler | {
                buffer: GPUBuffer;
            };
        }[];
    }): GPUBindGroup;
    createCommandEncoder(): GPUCommandEncoder;
    pushErrorScope(s: string): void;
    popErrorScope(): Promise<{
        message: string;
    } | null>;
}
interface GPUAdapter {
    readonly features: Set<string>;
    readonly limits: GPULimits;
    readonly info: {
        vendor: string;
        architecture: string;
        device: string;
        description: string;
        isFallbackAdapter?: boolean;
    };
    readonly isFallbackAdapter?: boolean;
    requestDevice(d: {
        requiredFeatures: string[];
        requiredLimits: Record<string, number>;
    }): Promise<GPUDevice>;
}
interface GPU {
    requestAdapter(d: {
        powerPreference: string;
        forceFallbackAdapter: boolean;
    }): Promise<GPUAdapter | null>;
    getPreferredCanvasFormat(): GPUTextureFormat;
}
interface Navigator {
    readonly gpu: GPU;
}
interface GPUCanvasContext {
    configure(d: {
        device: GPUDevice;
        format: GPUTextureFormat;
        alphaMode: string;
    }): void;
    getCurrentTexture(): GPUTexture;
}
interface OffscreenCanvas {
    getContext(contextId: 'webgpu'): GPUCanvasContext | null;
}
declare const GPUBufferUsage: {
    STORAGE: number;
    UNIFORM: number;
    COPY_SRC: number;
    COPY_DST: number;
    MAP_READ: number;
};
declare const GPUTextureUsage: {
    TEXTURE_BINDING: number;
    COPY_DST: number;
    RENDER_ATTACHMENT: number;
};
declare const GPUMapMode: {
    READ: number;
};
