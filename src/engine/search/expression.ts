import type { ScoreGrid } from './candidates';
/**
 * Query algebra over score maps. Every term is scored against the stored field
 * on its own; operators then combine the 0-1 maps cell by cell. These are
 * operations on similarity, not logical judgements about the scene.
 */
export type Expression = {
    type: 'phrase';
    text: string;
} | {
    type: 'selection';
} | {
    type: 'not';
    a: Expression;
} | {
    type: 'and' | 'or' | 'inside' | 'exclude';
    a: Expression;
    b: Expression;
} | {
    type: 'near';
    a: Expression;
    b: Expression;
    /** Source pixels; the caller's default when absent. */
    radius?: number;
};
export type Term = Extract<Expression, { type: 'phrase' | 'selection' }>;
interface Token {
    kind: 'word' | 'quoted' | 'open' | 'close' | 'operator';
    text: string;
    radius?: number;
}
function tokens(text: string): Token[] {
    return [...text.matchAll(/"([^"]*)"?|[()]|[^\s()"]+/g)].map(m => {
        if (m[1] !== undefined)
            return { kind: 'quoted', text: m[1].trim() };
        if (m[0] === '(' || m[0] === ')')
            return { kind: m[0] === '(' ? 'open' : 'close', text: m[0] };
        const near = /^NEAR\/(\d+)$/.exec(m[0]);
        if (near)
            return { kind: 'operator', text: 'NEAR', radius: Number(near[1]) };
        // Operators are upper case only, so "salt and pepper" stays one phrase.
        return { kind: /^(AND|OR|NOT|NEAR|INSIDE|EXCLUDE)$/.test(m[0]) ? 'operator' : 'word', text: m[0] };
    });
}
/**
 * Parses `building AND "solar panel"`, `vegetation NOT grass`, `pool NEAR/200 building`,
 * `similar_to(selection) AND red`. Binding, tightest first: NOT; NEAR, INSIDE, EXCLUDE; AND; OR.
 * The search box queries while the user types, so an operator still missing an
 * operand and an unclosed bracket are ignored instead of rejected.
 */
export function parse(text: string): Expression | undefined {
    const list = tokens(text);
    let i = 0;
    const operator = (...names: string[]) => list[i]?.kind === 'operator' && names.includes(list[i].text) ? list[i++] : undefined;
    const join = (type: 'and' | 'or', a?: Expression, b?: Expression): Expression | undefined => a && b ? { type, a, b } : a ?? b;
    const call = () => list[i]?.kind === 'word' && list[i].text === 'similar_to' && list[i + 1]?.kind === 'open';
    function primary(): Expression | undefined {
        if (call())
            i++;
        if (list[i]?.kind === 'open') {
            i++;
            const inner = or();
            if (list[i]?.kind === 'close')
                i++;
            return inner;
        }
        const words: string[] = [];
        let quoted = false;
        while ((list[i]?.kind === 'word' || list[i]?.kind === 'quoted') && !call()) {
            quoted ||= list[i].kind === 'quoted';
            if (list[i].text)
                words.push(list[i].text);
            i++;
        }
        const phrase = words.join(' ');
        if (!phrase)
            return undefined;
        return phrase === 'selection' && !quoted ? { type: 'selection' } : { type: 'phrase', text: phrase };
    }
    function unary(): Expression | undefined {
        if (!operator('NOT'))
            return primary();
        const a = unary();
        return a && { type: 'not', a };
    }
    function spatial(): Expression | undefined {
        let a = unary();
        for (let t = operator('NEAR', 'INSIDE', 'EXCLUDE'); t; t = operator('NEAR', 'INSIDE', 'EXCLUDE')) {
            const b = unary();
            if (!a || !b)
                a ??= b;
            else if (t.text === 'NEAR')
                a = { type: 'near', a, b, ...(t.radius === undefined ? {} : { radius: t.radius }) };
            else
                a = { type: t.text === 'INSIDE' ? 'inside' : 'exclude', a, b };
        }
        return a;
    }
    function and(): Expression | undefined {
        let a = spatial();
        // `a NOT b` reads as `a AND NOT b`.
        while (operator('AND') || (list[i]?.kind === 'operator' && list[i].text === 'NOT'))
            a = join('and', a, spatial());
        return a;
    }
    function or(): Expression | undefined {
        let a = and();
        while (operator('OR'))
            a = join('or', a, and());
        return a;
    }
    let result: Expression | undefined;
    while (i < list.length) {
        result = join('and', result, or());
        if (list[i]?.kind === 'close')
            i++;
    }
    return result;
}
export function terms(e: Expression, out: Term[] = []): Term[] {
    if (e.type === 'phrase' || e.type === 'selection')
        out.push(e);
    else {
        terms(e.a, out);
        if (e.type !== 'not')
            terms(e.b, out);
    }
    return out;
}
const FAR = 1e20;
/** Felzenszwalb-Huttenlocher squared distance transform of one row or column, in place. */
function sweep(f: Float64Array, offset: number, stride: number, n: number, d: Float64Array, v: Int32Array, z: Float64Array) {
    const at = (q: number) => f[offset + q * stride];
    let k = 0;
    v[0] = 0;
    z[0] = -Infinity;
    z[1] = Infinity;
    for (let q = 1; q < n; q++) {
        let s = (at(q) + q * q - (at(v[k]) + v[k] * v[k])) / (2 * q - 2 * v[k]);
        while (s <= z[k]) {
            k--;
            s = (at(q) + q * q - (at(v[k]) + v[k] * v[k])) / (2 * q - 2 * v[k]);
        }
        v[++k] = q;
        z[k] = s;
        z[k + 1] = Infinity;
    }
    k = 0;
    for (let q = 0; q < n; q++) {
        while (z[k + 1] < q)
            k++;
        d[q] = (q - v[k]) ** 2 + at(v[k]);
    }
    for (let q = 0; q < n; q++)
        f[offset + q * stride] = d[q];
}
/** 1 for cells whose centre lies within `radius` source pixels of a matching cell (score >= 0.5), else 0. */
export function within(scores: Float32Array, grid: ScoreGrid, radius: number) {
    const { width: w, height: h, cellWidth: cw, cellHeight: ch } = grid, f = new Float64Array(w * h), n = Math.max(w, h);
    const d = new Float64Array(n), v = new Int32Array(n), z = new Float64Array(n + 1), out = new Float32Array(w * h);
    for (let i = 0; i < f.length; i++)
        f[i] = scores[i] >= .5 ? 0 : FAR;
    for (let y = 0; y < h; y++)
        sweep(f, y * w, 1, w, d, v, z);
    // Rows are now in cells squared; rescale so the column sweep adds cells of height `ch`.
    const scale = (cw / ch) ** 2;
    for (let i = 0; i < f.length; i++)
        f[i] *= scale;
    for (let x = 0; x < w; x++)
        sweep(f, x, w, h, d, v, z);
    const limit = (radius / ch) ** 2;
    for (let i = 0; i < f.length; i++)
        out[i] = f[i] <= limit ? 1 : 0;
    return out;
}
/** Combines the terms' score maps, all on `grid`. `radius` is the default NEAR distance in source pixels. */
export function evaluate(e: Expression, term: (t: Term) => Float32Array, grid: ScoreGrid, radius: number): Float32Array {
    if (e.type === 'phrase' || e.type === 'selection')
        return term(e);
    const a = evaluate(e.a, term, grid, radius);
    if (e.type === 'not')
        return a.map(s => 1 - s);
    let b = evaluate(e.b, term, grid, radius);
    if (e.type === 'near')
        b = within(b, grid, e.radius ?? radius);
    switch (e.type) {
        case 'or': return a.map((s, i) => Math.max(s, b[i]));
        case 'inside': return a.map((s, i) => b[i] >= .5 ? s : 0);
        case 'exclude': return a.map((s, i) => b[i] >= .5 ? 0 : s);
        default: return a.map((s, i) => Math.min(s, b[i]));
    }
}
