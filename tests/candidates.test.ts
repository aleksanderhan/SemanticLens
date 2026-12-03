import test from 'node:test';
import assert from 'node:assert/strict';
import { extractCandidates } from '../src/engine/search/candidates.ts';
test('8-connectivity joins diagonals; scores are unscaled similarities', () => {
    const c = extractCandidates(new Float32Array([.8, 0, 0, .6]), new Uint8Array([1, 1, 1, 1]), { width: 2, height: 2, cellWidth: 14, cellHeight: 14 }, 28, 28, .5);
    assert.equal(c.length, 1);
    assert.equal(c[0].cells, 2);
    assert.equal(c[0].area, 392);
    assert.ok(Math.abs(c[0].mean - .7) < 1e-6);
    assert.equal(c[0].id, 'region-0');
});
test('invalid cells and NaNs cannot form candidates, negative scores remain searchable', () => {
    const c = extractCandidates(new Float32Array([-.4, .9, NaN, -.2]), new Uint8Array([1, 0, 1, 1]), { width: 4, height: 1, cellWidth: 14, cellHeight: 14 }, 56, 14, -.5);
    assert.equal(c.length, 2);
    assert.equal(c[0].id, 'region-3');
    assert.equal(c[1].id, 'region-0');
});
test('partial edge cells clip area and bounds, one-cell components are retained', () => {
    const c = extractCandidates(new Float32Array([0, 0, 0, .9]), new Uint8Array([1, 1, 1, 1]), { width: 2, height: 2, cellWidth: 14, cellHeight: 14 }, 15, 16, .5)[0];
    assert.equal(c.area, 2);
    assert.deepEqual(c.box, { x0: 14, y0: 14, x1: 15, y1: 16 });
    assert.equal(c.cells, 1);
});
test('no matches produces an empty result', () => assert.deepEqual(extractCandidates(new Float32Array([.1]), new Uint8Array([1]), { width: 1, height: 1, cellWidth: 14, cellHeight: 14 }, 1, 1, .5), []));
