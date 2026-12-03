import test from 'node:test';
import assert from 'node:assert/strict';
import { chunksFor, clampRect, fitRect, gridSize, intersects, screenToSource, taper, tileCount, tilesFor, validateDimensions } from '../src/shared/geometry.ts';
test('4096 square matches the spec exactly', () => {
    assert.equal(tileCount(4096), 9);
    assert.equal(gridSize(4096), 256);
    assert.equal(tilesFor(4096, 4096).length, 81);
    assert.equal(gridSize(4096) ** 2 * 1152 * 2, 150994944);
    assert.deepEqual(tilesFor(4096, 4096).at(-1), { index: 80, x: 3584, y: 3584 });
});
test('aligned tiling covers every source cell, with no zero blend weights', () => {
    for (const [w, h] of [[1, 1], [16, 17], [512, 512], [513, 513], [960, 961], [4096, 117], [8192, 1401]]) {
        const gw = gridSize(w), gh = gridSize(h), weights = new Float64Array(gw * gh);
        for (const t of tilesFor(w, h))
            for (let y = 0; y < 32; y++)
                for (let x = 0; x < 32; x++) {
                    const gx = t.x / 16 + x, gy = t.y / 16 + y;
                    if (gx >= gw || gy >= gh)
                        continue;
                    weights[gy * gw + gx] += taper(x, t.x > 0, t.x + 512 < w) * taper(y, t.y > 0, t.y + 512 < h);
                }
        assert.ok(weights.every(n => n > 0));
        assert.ok(weights.every(n => Math.abs(n - 1) < 1e-12));
    }
});
test('chunks partition the grid without monolithic bindings or missed tile contributions', () => {
    const chunks = chunksFor(256, 256), seen = new Uint8Array(256 * 256), tiles = tilesFor(4096, 4096);
    for (const c of chunks) {
        assert.ok(c.width <= 64 && c.height <= 64);
        assert.ok(tiles.some(t => intersects(t, c)));
        for (let y = c.y; y < c.y + c.height; y++)
            for (let x = c.x; x < c.x + c.width; x++)
                seen[y * 256 + x]++;
    }
    assert.ok(seen.every(n => n === 1));
});
test('source coordinates stay independent of viewport size and reverse selections clamp', () => {
    const r = { x0: 100, y0: 200, x1: 300, y1: 400 }, camera = fitRect(r, 1000, 800);
    assert.deepEqual(screenToSource(500, 400, camera, 1000, 800), { x: 200, y: 300 });
    assert.deepEqual(clampRect({ x0: 500, y0: -5, x1: -20, y1: 60 }, 400, 50), { x0: 0, y0: 0, x1: 400, y1: 50 });
    assert.equal(screenToSource(500 + camera.scale * 20, 400, camera, 1000, 800).x, 220);
});
test('size limit rejects excess pixels, axes, and adapter limits', () => {
    validateDimensions(6000, 4000);
    assert.throws(() => validateDimensions(6001, 4000));
    assert.throws(() => validateDimensions(8193, 1));
    assert.throws(() => validateDimensions(4097, 1, 4096));
    assert.throws(() => validateDimensions(0, 1));
});
