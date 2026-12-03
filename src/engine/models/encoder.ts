import { ENCODERS, type EncoderId } from '../../shared/config';
import { loadManifest, type GraphKind, type Manifest } from './manifest';
import { Model } from './radseg';
export type Feed = GPUBuffer | Float32Array;
/**
 * What indexing, search and the parity gate need from a model set. The manifest
 * carries everything that differs between encoders (feature width, prompt
 * templates, score calibration), so no caller names a concrete model.
 */
export interface Encoder {
    readonly manifest: Manifest;
    /** Create the sessions used while indexing an image. */
    visionReady(): Promise<void>;
    tokenizerReady(): Promise<unknown>;
    /** Run one graph on GPU buffers; `batch` replaces the leading dimension of every tensor. */
    run(kind: GraphKind, feeds: Record<string, Feed>, outputs: Record<string, GPUBuffer>, batch?: number): Promise<void>;
    /** Unit text feature for one prompt, written to `output`; true if the prompt was truncated. */
    encodeText(text: string, output: GPUBuffer): Promise<boolean>;
    dispose(): Promise<void>;
}
/** Manifest of an installed encoder, and its hash: the identity of the fields built with it. */
export function describeEncoder(id: EncoderId) {
    return loadManifest(ENCODERS.find(e => e.id === id)!.base);
}
export function createEncoder(device: GPUDevice, manifest: Manifest, progress: (message: string) => void): Encoder {
    if (manifest.family === 'radseg')
        return new Model(device, manifest, progress);
    throw new Error(`No implementation for the “${manifest.family}” encoder family.`);
}
