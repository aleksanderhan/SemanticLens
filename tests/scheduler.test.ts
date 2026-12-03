import test from 'node:test';
import assert from 'node:assert/strict';
import { Scheduler } from '../src/engine/scheduler.ts';
test('GPU tasks serialize and a failure does not block the next image', async () => {
    const scheduler = new Scheduler(), order: string[] = [];
    let release!: () => void;
    const gate = new Promise<void>(r => release = r);
    scheduler.enqueue(async () => { order.push('first-start'); await gate; order.push('first-end'); }, () => assert.fail());
    scheduler.enqueue(async () => { order.push('second'); throw new Error('cancelled'); }, () => order.push('handled'));
    const finish = new Promise<void>(resolve => scheduler.enqueue(async () => { order.push('third'); resolve(); }, () => assert.fail()));
    await Promise.resolve();
    assert.deepEqual(order, ['first-start']);
    release();
    await finish;
    assert.deepEqual(order, ['first-start', 'first-end', 'second', 'handled', 'third']);
});
