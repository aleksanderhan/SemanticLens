import test from 'node:test';
import assert from 'node:assert/strict';
import { evaluate, parse, terms, within, type Term } from '../src/engine/search/expression.ts';
const phrase = (text: string) => ({ type: 'phrase', text });
test('a plain phrase stays one term, including lower-case "and" and quoted operators', () => {
    assert.deepEqual(parse('solar panel'), phrase('solar panel'));
    assert.deepEqual(parse('salt and pepper'), phrase('salt and pepper'));
    assert.deepEqual(parse('"NOT" sign'), phrase('NOT sign'));
    assert.deepEqual(parse('"selection"'), phrase('selection'));
    assert.equal(parse('   '), undefined);
});
test('operators bind NOT, then spatial, then AND, then OR', () => {
    assert.deepEqual(parse('building AND solar panel'), { type: 'and', a: phrase('building'), b: phrase('solar panel') });
    assert.deepEqual(parse('vegetation NOT grass'), { type: 'and', a: phrase('vegetation'), b: { type: 'not', a: phrase('grass') } });
    assert.deepEqual(parse('a OR b AND c NEAR d'), { type: 'or', a: phrase('a'), b: { type: 'and', a: phrase('b'), b: { type: 'near', a: phrase('c'), b: phrase('d') } } });
    assert.deepEqual(parse('(a OR b) AND c'), { type: 'and', a: { type: 'or', a: phrase('a'), b: phrase('b') }, b: phrase('c') });
    assert.deepEqual(parse('pool NEAR/200 building'), { type: 'near', a: phrase('pool'), b: phrase('building'), radius: 200 });
    assert.deepEqual(parse('car INSIDE road EXCLUDE shadow'), { type: 'exclude', a: { type: 'inside', a: phrase('car'), b: phrase('road') }, b: phrase('shadow') });
});
test('the selection is a term, bare or as similar_to(selection)', () => {
    const expected = { type: 'and', a: { type: 'selection' }, b: phrase('red') };
    assert.deepEqual(parse('similar_to(selection) AND red'), expected);
    assert.deepEqual(parse('selection AND red'), expected);
    assert.deepEqual(terms(parse('similar_to(selection) AND red NOT (car OR selection)')!).map(t => t.type === 'phrase' ? t.text : '@'), ['@', 'red', 'car', '@']);
});
test('half-typed queries parse as the part that is complete', () => {
    assert.deepEqual(parse('building AND'), phrase('building'));
    assert.deepEqual(parse('building AND NOT'), phrase('building'));
    assert.deepEqual(parse('AND building'), phrase('building'));
    assert.deepEqual(parse('(building OR tree'), { type: 'or', a: phrase('building'), b: phrase('tree') });
    assert.deepEqual(parse('building) tree'), { type: 'and', a: phrase('building'), b: phrase('tree') });
    assert.deepEqual(parse('pool NEAR'), phrase('pool'));
    assert.deepEqual(parse('"solar pan'), phrase('solar pan'));
    assert.equal(parse('NOT'), undefined);
    assert.equal(parse('()'), undefined);
});
test('score maps combine cell by cell', () => {
    const grid = { width: 4, height: 1, cellWidth: 16, cellHeight: 16 };
    const maps: Record<string, number[]> = { a: [.9, .8, .2, .1], b: [.7, .1, .9, .2] };
    const run = (q: string) => [...evaluate(parse(q)!, (t: Term) => new Float32Array(maps[(t as { text: string }).text]), grid, 16)].map(v => Math.round(v * 10) / 10);
    assert.deepEqual(run('a AND b'), [.7, .1, .2, .1]);
    assert.deepEqual(run('a OR b'), [.9, .8, .9, .2]);
    assert.deepEqual(run('a NOT b'), [.3, .8, .1, .1]);
    assert.deepEqual(run('a INSIDE b'), [.9, 0, .2, 0]);
    assert.deepEqual(run('a EXCLUDE b'), [0, .8, 0, .1]);
    assert.deepEqual(run('a NEAR b'), [.9, .8, .2, .1]);
    assert.deepEqual(run('a NEAR/0 b'), [.9, 0, .2, 0]);
});
test('NEAR measures Euclidean distance in source pixels on non-square cells', () => {
    const grid = { width: 9, height: 9, cellWidth: 10, cellHeight: 20 }, scores = new Float32Array(81);
    scores[4 * 9 + 4] = 1;
    const near = within(scores, grid, 25);
    for (let y = 0; y < 9; y++)
        for (let x = 0; x < 9; x++)
            assert.equal(near[y * 9 + x], Math.hypot((x - 4) * 10, (y - 4) * 20) <= 25 ? 1 : 0, `${x},${y}`);
    assert.ok(within(new Float32Array(81), grid, 1e6).every(v => v === 0));
});
