export interface Rect {
    x0: number;
    y0: number;
    x1: number;
    y1: number;
}
export interface Camera {
    x: number;
    y: number;
    scale: number;
}
export interface ChunkLayout {
    x: number;
    y: number;
    width: number;
    height: number;
}
export interface Tile {
    x: number;
    y: number;
    index: number;
}
export const gridSize = (s: number) => Math.ceil(s / 16);
export const tileCount = (s: number) => Math.max(1, Math.ceil((s - 512) / 448) + 1);
export function tilesFor(width: number, height: number): Tile[] {
    return Array.from({ length: tileCount(width) * tileCount(height) }, (_, index) => ({ index, x: (index % tileCount(width)) * 448, y: Math.floor(index / tileCount(width)) * 448 }));
}
export function chunksFor(width: number, height: number): ChunkLayout[] {
    const result: ChunkLayout[] = [];
    for (let y = 0; y < height; y += 64)
        for (let x = 0; x < width; x += 64)
            result.push({ x, y, width: Math.min(64, width - x), height: Math.min(64, height - y) });
    return result;
}
export function intersects(tile: Tile, c: ChunkLayout) {
    return tile.x / 16 < c.x + c.width && tile.x / 16 + 32 > c.x && tile.y / 16 < c.y + c.height && tile.y / 16 + 32 > c.y;
}
export function taper(k: number, leading: boolean, trailing: boolean): number {
    return (leading && k < 4 ? (k + .5) / 4 : 1) * (trailing && k >= 28 ? (31.5 - k) / 4 : 1);
}
export function clampRect(r: Rect, width: number, height: number): Rect {
    return { x0: Math.max(0, Math.min(width, Math.min(r.x0, r.x1))), y0: Math.max(0, Math.min(height, Math.min(r.y0, r.y1))), x1: Math.max(0, Math.min(width, Math.max(r.x0, r.x1))), y1: Math.max(0, Math.min(height, Math.max(r.y0, r.y1))) };
}
export function screenToSource(x: number, y: number, camera: Camera, w: number, h: number) {
    return { x: (x - w / 2) / camera.scale + camera.x, y: (y - h / 2) / camera.scale + camera.y };
}
export function fitRect(r: Rect, w: number, h: number, margin = .9): Camera {
    return { x: (r.x0 + r.x1) / 2, y: (r.y0 + r.y1) / 2, scale: margin * Math.min(w / Math.max(1, r.x1 - r.x0), h / Math.max(1, r.y1 - r.y0)) };
}
export function validateDimensions(w: number, h: number, limit = 8192) {
    if (w < 1 || h < 1 || w > Math.min(8192, limit) || h > Math.min(8192, limit) || w * h > 24000000)
        throw new Error('Image exceeds 24 million pixels, 8192 pixels per axis, or this GPU’s texture limit. Choose a smaller source image.');
}
/** Size the image is resampled to for the SAM embedding: longer side 1024, both multiples of 16. */
export function samSize(width: number, height: number) {
    const short = (a: number, b: number) => Math.max(16, Math.floor(a * 64 / b) * 16);
    return width >= height ? { width: 1024, height: short(height, width) } : { width: short(width, height), height: 1024 };
}
