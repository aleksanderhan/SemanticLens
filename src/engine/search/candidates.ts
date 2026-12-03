import type { Candidate } from '../../shared/protocol';
/** Layout of a score grid over the image: `width` x `height` cells of `cellWidth` x `cellHeight` source pixels. */
export interface ScoreGrid {
    width: number;
    height: number;
    cellWidth: number;
    cellHeight: number;
}
export function extractCandidates(scores: Float32Array, valid: Uint8Array, grid: ScoreGrid, width: number, height: number, threshold: number): Candidate[] {
    const gw = grid.width, gh = grid.height, cw = grid.cellWidth, ch = grid.cellHeight;
    const seen = new Uint8Array(scores.length), queue = new Int32Array(scores.length), result: Candidate[] = [];
    for (let seed = 0; seed < scores.length; seed++) {
        if (seen[seed] || !valid[seed] || !Number.isFinite(scores[seed]) || scores[seed] < threshold)
            continue;
        let head = 0, tail = 1, sum = 0, max = -Infinity, area = 0;
        let x0 = gw, y0 = gh, x1 = 0, y1 = 0;
        queue[0] = seed;
        seen[seed] = 1;
        while (head < tail) {
            const i = queue[head++], x = i % gw, y = Math.floor(i / gw);
            sum += scores[i];
            max = Math.max(max, scores[i]);
            area += (Math.min((x + 1) * cw, width) - x * cw) * (Math.min((y + 1) * ch, height) - y * ch);
            x0 = Math.min(x0, x);
            y0 = Math.min(y0, y);
            x1 = Math.max(x1, x + 1);
            y1 = Math.max(y1, y + 1);
            for (let dy = -1; dy <= 1; dy++)
                for (let dx = -1; dx <= 1; dx++) {
                    const nx = x + dx, ny = y + dy, n = ny * gw + nx;
                    if (nx < 0 || nx >= gw || ny < 0 || ny >= gh || seen[n] || !valid[n] || !Number.isFinite(scores[n]) || scores[n] < threshold)
                        continue;
                    seen[n] = 1;
                    queue[tail++] = n;
                }
        }
        result.push({ id: `region-${seed}`, box: { x0: x0 * cw, y0: y0 * ch, x1: Math.min(width, x1 * cw), y1: Math.min(height, y1 * ch) }, max, mean: sum / tail, area, cells: tail });
    }
    return result.sort((a, b) => b.max - a.max || a.id.localeCompare(b.id));
}
