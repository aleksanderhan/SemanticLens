import type { Camera, Rect } from './geometry';
import type { EncoderId } from './config';
export type Mode = 'heatmap' | 'isolate' | 'outline';
export interface Overlay {
    threshold: number;
    opacity: number;
    mode: Mode;
}
export interface Candidate {
    id: string;
    box: Rect;
    max: number;
    mean: number;
    area: number;
    cells: number;
}
export interface FieldHeader {
    schemaVersion: 2;
    sourceHash: string;
    modelManifestHash: string;
    indexRevision: string;
    imageWidth: number;
    imageHeight: number;
    gridWidth: number;
    gridHeight: number;
    patchSize: 16;
    dimensions: number;
    dtype: 'float16';
    chunkCells: 64;
    complete: boolean;
}
export type Command = {
    type: 'init';
    canvas: OffscreenCanvas;
    width: number;
    height: number;
    dpr: number;
    requestId: number;
} | {
    type: 'openImage';
    file: Blob;
    name: string;
    generation: number;
    requestId: number;
    batchSize: number;
    encoder: EncoderId;
} | {
    type: 'reopen';
    hash: string;
    generation: number;
    requestId: number;
    batchSize: number;
    encoder: EncoderId;
} | {
    type: 'cancelIndex' | 'closeImage';
    generation: number;
    requestId: number;
} | {
    type: 'queryText';
    text: string;
    /** The box the `selection` term refers to, if one is drawn. */
    selection?: Rect;
    generation: number;
    requestId: number;
    queryId: number;
} | {
    type: 'queryRegion';
    rect: Rect;
    generation: number;
    requestId: number;
    queryId: number;
} | {
    type: 'setView';
    camera: Camera;
    width: number;
    height: number;
    dpr: number;
    generation: number;
} | {
    type: 'setOverlay';
    overlay: Overlay;
    generation: number;
} | {
    type: 'selectCandidate';
    id: string;
    generation: number;
} | {
    type: 'library' | 'clearModels';
    requestId: number;
} | {
    type: 'deleteImage';
    hash: string;
    requestId: number;
};
export type Event = {
    type: 'ready';
    adapter: string;
} | {
    type: 'imageReady';
    generation: number;
    width: number;
    height: number;
    name: string;
} | {
    type: 'modelProgress';
    generation: number;
    message: string;
    /** Share of the current download, 0-1; absent for stages without a measure. */
    fraction?: number;
} | {
    type: 'indexProgress';
    generation: number;
    done: number;
    total: number;
    elapsed: number;
} | {
    type: 'fieldReady';
    generation: number;
    header: FieldHeader;
    cached: boolean;
    saved: boolean;
    /** Label of the encoder that built the field. */
    encoder: string;
} | {
    type: 'queryResult';
    generation: number;
    queryId: number;
    candidates: Candidate[];
    latency: number;
    range: [
        number,
        number
    ];
    warning?: string;
} | {
    type: 'fit';
    generation: number;
    rect: Rect;
} | {
    type: 'error';
    generation?: number;
    requestId?: number;
    code: string;
    message: string;
} | {
    type: 'cancelled' | 'closed';
    generation: number;
} | {
    type: 'library';
    images: {
        hash: string;
        name: string;
        width: number;
        height: number;
    }[];
    bytes: number;
} | {
    type: 'notice';
    message: string;
};
