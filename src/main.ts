import './style.css';
import type { Command, Event, Candidate, Mode } from './shared/protocol';
import type { Rect } from './shared/geometry';
import { DEFAULT_ENCODER, ENCODERS, SITE_BASE, isEncoderId, type EncoderId } from './shared/config';
import { ViewportInput } from './ui/viewport-input';
/** Search expression examples for the Operators tab. */
const OPERATORS = [
    ['building AND solar panel', 'both match'],
    ['pool OR pond', 'either matches'],
    ['vegetation NOT grass', 'first, where the second does not match'],
    ['pool NEAR building', 'first, close to the second'],
    ['pool NEAR/200 building', 'the same, within 200 px'],
    ['window INSIDE building', 'first, only on the second'],
    ['road EXCLUDE car', 'first, with the second cut out'],
    ['selection AND red', 'like the box you Shift-dragged'],
];
document.querySelector<HTMLDivElement>('#app')!.innerHTML = `
  <header class="topbar">
    <a class="brand" href="${SITE_BASE}" aria-label="SemanticLens home"><span class="brand-mark">◈</span> Semantic<span>Lens</span><span class="prototype">PROTOTYPE</span></a>
    <form id="search-form" role="search"><span class="search-icon" aria-hidden="true">⌕</span><input id="query" aria-label="Search within the image" placeholder="Search inside your image…" autocomplete="off" disabled><kbd>↵</kbd></form>
    <button id="open" class="primary">Open image</button><input id="file" type="file" accept="image/jpeg,image/png,image/webp" hidden>
  </header>
  <div id="notice" class="notice" role="status" hidden></div>
  <div id="error" class="error" role="alert" hidden><div><strong id="error-title">Unable to continue</strong><p id="error-message"></p></div><button id="dismiss-error" aria-label="Dismiss error">×</button></div>
  <main>
    <section class="workspace" aria-label="Image workspace">
      <div class="imagebar"><div><span id="image-name">No image open</span><span id="dimensions" class="muted"></span></div><div class="view-tools"><button id="pan" class="tool active" aria-pressed="true">Pan</button><button id="region" class="tool" aria-pressed="false">Select region</button><span class="divider"></span><button id="zoom-out" aria-label="Zoom out">−</button><output id="zoom">Fit</output><button id="zoom-in" aria-label="Zoom in">+</button><button id="fit">Fit</button><button id="close" aria-label="Close image" title="Close image">×</button></div></div>
      <div id="viewport" tabindex="0" aria-label="Image viewer. Drag to pan, scroll to zoom, Shift-drag to select a reference region.">
        <canvas id="canvas"></canvas>
        <div id="welcome" class="welcome"><div class="lens-art" aria-hidden="true"><i></i><i></i><i></i><span>⌕</span></div><span class="eyebrow">A CLOSER LOOK</span><h1>Find meaning.<br><span>Inside your images.</span></h1><p>Open an image. Search with a phrase.<br>See matching regions in their original context.</p><button id="welcome-open" class="primary">Choose an image</button><span class="drop-hint">or drop a JPEG, PNG, or WebP here</span><div class="local-note"><span>◉</span> Your images stay on this device.</div><div class="local-note"><span>↓</span> The first image downloads ${ENCODERS[0].download} of model files, kept in this browser.</div></div>
        <div id="drop-zone" hidden>Drop to open image</div>
        <div id="progress" hidden><div class="progress-top"><span id="progress-text">Preparing…</span><button id="cancel">Cancel indexing</button></div><progress id="progress-bar" max="1"></progress></div>
        <div class="canvas-help" id="canvas-help" hidden>Scroll to zoom <span>·</span> Drag to pan <span>·</span> Shift + drag to select</div>
      </div>
    </section>
    <aside>
      <section class="search-panel"><div class="section-title"><h2>Search</h2><span class="small-tag">ENCODE ONCE</span></div><div class="tabs" role="group" aria-label="Search mode"><button id="text-tab" class="active" aria-pressed="true">Text</button><button id="region-tab" aria-pressed="false">Reference region</button><button id="help-tab" aria-pressed="false">Operators</button></div><p id="search-help" class="muted">Describe what you want to find. Search becomes available after indexing.</p><button id="find-similar" class="wide" hidden disabled>Find similar regions</button><p id="selection-info" class="muted" hidden></p><div id="expression-help" hidden><p class="muted">Combine terms with upper-case operators. Click an example to run it.</p><dl>${OPERATORS.map(([example, meaning]) => `<dt><button type="button" class="example">${example}</button></dt><dd>${meaning}</dd>`).join('')}</dl><p class="muted">Brackets group terms. Quote a phrase to use an operator word literally. Results combine similarity scores, so they are not strict logic.</p></div></section>
      <section class="overlay-panel"><div class="section-title"><h2>Relevance</h2><span id="query-time" class="muted">—</span></div>
        <label class="slider-label" for="threshold">Score threshold <output id="threshold-value">0.50</output></label><input id="threshold" type="range" min="-1" max="1" step="0.01" value="0.5"><div class="range-labels"><span>Broader</span><span>Stricter</span></div>
        <label class="slider-label opacity-label" for="opacity">Overlay opacity <output id="opacity-value">55%</output></label><input id="opacity" type="range" min="0" max="1" step="0.01" value="0.55">
        <label class="select-label" for="render-mode">Display<select id="render-mode"><option value="heatmap">Heatmap</option><option value="isolate">Isolate matches</option><option value="outline">Region bounds</option></select></label><div class="color-scale"></div><div class="range-labels"><span>0</span><span>1 score</span></div>
      </section>
      <section class="candidate-panel"><div class="section-title"><h2>Candidate regions</h2><span id="candidate-count" class="count">0</span></div><div id="candidates" class="candidates"><div class="empty-candidates"><span>⌖</span><p>Your matches will appear here.</p><small>Regions show semantic similarity.<br>They are not detected object instances.</small></div></div><button id="more" hidden class="wide">Show more regions</button><button id="export" hidden class="quiet wide">Export region JSON</button></section>
      <details class="storage-panel"><summary>Local storage & setup</summary><p id="storage-use" class="muted">Checking browser storage…</p><label class="select-label" for="encoder">Encoder<select id="encoder"></select></label><p class="muted">Each encoder builds its own index. Switching re-opens the current image.</p><label class="select-label" for="batch-size">Index batch size<select id="batch-size"><option>4</option><option>3</option><option>2</option><option>1</option></select></label><p class="muted">Lower batches use less activation memory. Spatial resolution stays at 16 pixels.</p><div id="library"></div><button id="clear-models" class="quiet wide">Clear model download cache</button><p class="muted">Model setup instructions are in the project README.md.</p></details>
    </aside>
  </main>
  <footer><div><span id="gpu-dot" class="status-dot"></span><span id="hardware">Checking WebGPU</span><span class="footer-divider">/</span><span id="encoder-name">FP16</span></div><span id="status" role="status">Starting engine…</span><span class="privacy">Local processing · No uploads</span></footer>`;
const el = <T extends HTMLElement = HTMLElement>(id: string) => document.getElementById(id) as T;
const worker = new Worker(new URL('./engine/worker.ts', import.meta.url), { type: 'module' });
let generation = 0, requestId = 0, queryId = 0, ready = false, hardwareReady = false, mode: 'text' | 'region' = 'text', help = false, rect: Rect | undefined;
let thresholds = { text: .5, region: .5 }, candidateList: Candidate[] = [], shown = 0, queryTimer: ReturnType<typeof setTimeout>;
let currentName = '', errorCode = '';
/** The open image, as it can be opened again with another encoder. */
let current: { file: File } | { hash: string } | undefined;
const encoderSelect = el<HTMLSelectElement>('encoder');
function encoder(): EncoderId { return isEncoderId(encoderSelect.value) ? encoderSelect.value : DEFAULT_ENCODER; }
function load(source: NonNullable<typeof current>) {
    if (!hardwareReady) {
        showError('A hardware WebGPU adapter with shader-f16 is required. Resolve the browser/GPU error first.');
        return;
    }
    reset();
    current = source;
    const common = { generation, requestId: ++requestId, batchSize: Number(el<HTMLSelectElement>('batch-size').value), encoder: encoder() };
    post('file' in source ? { type: 'openImage', file: source.file, name: source.file.name, ...common } : { type: 'reopen', hash: source.hash, ...common });
}
for (const e of ENCODERS)
    encoderSelect.add(new Option(e.label, e.id));
encoderSelect.value = isEncoderId(localStorage.getItem('semanticlens-encoder')) ? localStorage.getItem('semanticlens-encoder')! : DEFAULT_ENCODER;
encoderSelect.onchange = () => {
    localStorage.setItem('semanticlens-encoder', encoder());
    if (current)
        load(current);
};
// Mark encoders whose model files have not been exported; they stay selectable so the error explains the fix.
for (const e of ENCODERS)
    fetch(`${e.base}manifest.json`, { cache: 'no-cache' }).then(r => r.ok && !r.headers.get('content-type')?.includes('text/html')).catch(() => false).then(installed => {
        if (!installed)
            [...encoderSelect.options].find(o => o.value === e.id)!.text = `${e.label} (not installed)`;
    });
const post = (command: Command) => worker.postMessage(command);
const viewport = el('viewport'), query = el<HTMLInputElement>('query'), file = el<HTMLInputElement>('file');
const input = new ViewportInput(viewport, () => sendView(), r => { rect = r; setMode('region'); el('selection-info').hidden = false; el('selection-info').textContent = `${Math.round(r.x1 - r.x0)} × ${Math.round(r.y1 - r.y0)} px selected`; el<HTMLButtonElement>('find-similar').disabled = !ready; });
function sendView() { post({ type: 'setView', generation, camera: input.camera, width: viewport.clientWidth, height: viewport.clientHeight, dpr: devicePixelRatio }); el('zoom').textContent = `${Math.round(input.camera.scale * 100)}%`; }
function overlay() { post({ type: 'setOverlay', generation, overlay: { threshold: Number(el<HTMLInputElement>('threshold').value), opacity: Number(el<HTMLInputElement>('opacity').value), mode: el<HTMLSelectElement>('render-mode').value as Mode } }); }
function showError(message: string, title = 'Unable to continue') { el('error').hidden = false; el('error-title').textContent = title; el('error-message').textContent = message; }
function status(message: string) { el('status').textContent = message; }
function reset() { generation++; queryId = 0; ready = false; rect = undefined; query.disabled = true; query.value = ''; clearTimeout(queryTimer); candidateList = []; renderCandidates(); el('error').hidden = true; el('notice').hidden = true; el('progress').hidden = false; el('progress-text').textContent = 'Opening image…'; el<HTMLProgressElement>('progress-bar').removeAttribute('value'); el('selection-info').hidden = true; el<HTMLButtonElement>('find-similar').disabled = true; el('query-time').textContent = '—'; status('Opening image…'); }
function openImage(f: File) { load({ file: f }); }
for (const id of ['open', 'welcome-open'])
    el(id).onclick = () => file.click();
file.onchange = () => { if (file.files?.[0])
    openImage(file.files[0]); file.value = ''; };
let dropDepth = 0;
document.addEventListener('dragover', e => { e.preventDefault(); });
document.addEventListener('dragenter', e => { e.preventDefault(); dropDepth++; el('drop-zone').hidden = false; });
document.addEventListener('dragleave', () => { if (--dropDepth <= 0) {
    el('drop-zone').hidden = true;
    dropDepth = 0;
} });
document.addEventListener('drop', e => { e.preventDefault(); dropDepth = 0; el('drop-zone').hidden = true; if (e.dataTransfer?.files[0])
    openImage(e.dataTransfer.files[0]); });
function submit() { clearTimeout(queryTimer); if (!ready || !query.value.trim())
    return; setMode('text'); status('Searching…'); post({ type: 'queryText', text: query.value, selection: rect, generation, requestId: ++requestId, queryId: ++queryId }); }
el('search-form').onsubmit = e => { e.preventDefault(); submit(); };
query.oninput = () => { clearTimeout(queryTimer); queryTimer = setTimeout(submit, 250); };
function setMode(value: 'text' | 'region') {
    mode = value;
    input.selecting = value === 'region';
    viewport.classList.toggle('selecting', input.selecting);
    for (const [id, active] of [['text-tab', !help && value === 'text'], ['region-tab', !help && value === 'region'], ['help-tab', help], ['pan', value === 'text'], ['region', value === 'region']] as const) {
        el(id).classList.toggle('active', active);
        el(id).setAttribute('aria-pressed', String(active));
    }
    el('find-similar').hidden = help || value !== 'region';
    el('search-help').hidden = help;
    el('expression-help').hidden = !help;
    el('search-help').textContent = value === 'text' ? 'Describe what you want to find. Terms can be combined: see Operators.' : 'Drag a tight rectangle over a visual example, then find similar regions in this image.';
    el<HTMLInputElement>('threshold').value = String(thresholds[value]);
    el('threshold-value').textContent = thresholds[value].toFixed(2);
    overlay();
}
el('pan').onclick = () => setMode('text');
el('region').onclick = () => setMode('region');
el('text-tab').onclick = () => { help = false; setMode('text'); };
el('region-tab').onclick = () => { help = false; setMode('region'); };
el('help-tab').onclick = () => { help = true; setMode(mode); };
for (const example of document.querySelectorAll<HTMLButtonElement>('#expression-help .example'))
    example.onclick = () => { query.value = example.textContent!; query.focus(); submit(); };
el('find-similar').onclick = () => { if (ready && rect) {
    status('Searching reference…');
    post({ type: 'queryRegion', rect, generation, requestId: ++requestId, queryId: ++queryId });
} };
el('fit').onclick = () => input.fit();
el('close').onclick = () => {
    generation++; queryId++; ready = false; rect = undefined; currentName = ''; current = undefined;
    clearTimeout(queryTimer); query.value = ''; query.disabled = true;
    input.width = 0; input.height = 0;
    candidateList = []; renderCandidates();
    el('welcome').hidden = false; el('progress').hidden = true; el('canvas-help').hidden = true;
    el('selection-info').hidden = true; el<HTMLButtonElement>('find-similar').disabled = true;
    el('image-name').textContent = 'No image open'; el('dimensions').textContent = '';
    el('query-time').textContent = '—'; el('error').hidden = true;
    post({ type: 'closeImage', generation, requestId: ++requestId });
    status('Open an image to begin');
};
el('zoom-in').onclick = () => input.zoom(1.25);
el('zoom-out').onclick = () => input.zoom(.8);
el<HTMLInputElement>('threshold').oninput = () => { thresholds[mode] = Number(el<HTMLInputElement>('threshold').value); el('threshold-value').textContent = thresholds[mode].toFixed(2); overlay(); };
el<HTMLInputElement>('opacity').oninput = () => { el('opacity-value').textContent = `${Math.round(Number(el<HTMLInputElement>('opacity').value) * 100)}%`; overlay(); };
el('render-mode').onchange = overlay;
el('cancel').onclick = () => { post({ type: 'cancelIndex', generation, requestId: ++requestId }); status('Cancelling at the next safe batch boundary…'); };
el('dismiss-error').onclick = () => { el('error').hidden = true; };
el('clear-models').onclick = () => post({ type: 'clearModels', requestId: ++requestId });
function renderCandidates(append = false) {
    const list = el('candidates');
    if (!append) {
        list.replaceChildren();
        shown = 0;
    }
    el('candidate-count').textContent = String(candidateList.length);
    if (!candidateList.length) {
        const p = document.createElement('p');
        p.className = 'candidate-empty';
        p.textContent = ready ? 'No regions meet this threshold. Try a broader phrase or lower the threshold.' : 'Open and index an image to find matching regions.';
        list.append(p);
    }
    const end = Math.min(shown + 100, candidateList.length);
    for (let i = shown; i < end; i++) {
        const c = candidateList[i], button = document.createElement('button');
        button.className = 'candidate';
        button.setAttribute('aria-label', `Region ${i + 1}, similarity ${c.max.toFixed(3)}`);
        const number = document.createElement('span');
        number.className = 'candidate-number';
        number.textContent = String(i + 1).padStart(2, '0');
        const details = document.createElement('span');
        const label = document.createElement('strong');
        label.textContent = `Region ${i + 1}`;
        const size = document.createElement('small');
        size.textContent = `${c.box.x1 - c.box.x0} × ${c.box.y1 - c.box.y0} px · ${c.cells} cells`;
        details.append(label, size);
        const score = document.createElement('span');
        score.className = 'candidate-score';
        score.textContent = c.max.toFixed(3);
        button.append(number, details, score);
        button.onclick = () => { list.querySelectorAll('.active').forEach(b => b.classList.remove('active')); button.classList.add('active'); post({ type: 'selectCandidate', generation, id: c.id }); };
        list.append(button);
    }
    shown = end;
    el('more').hidden = shown >= candidateList.length;
    el('export').hidden = !candidateList.length;
}
el('more').onclick = () => renderCandidates(true);
el('export').onclick = () => {
    const blob = new Blob([JSON.stringify({ source: currentName, coordinates: 'oriented source pixels; half-open rectangles', description: 'Semantic regions, not object detections. Similarity is not confidence.', threshold: thresholds[mode], regions: candidateList }, null, 2)], { type: 'application/json' });
    const url = URL.createObjectURL(blob), a = document.createElement('a');
    a.href = url;
    a.download = 'semanticlens-regions.json';
    a.click();
    setTimeout(() => URL.revokeObjectURL(url), 1000);
};
worker.onmessage = (e: MessageEvent<Event>) => {
    const m = e.data;
    if ('generation' in m && m.generation !== undefined && m.generation !== generation)
        return;
    switch (m.type) {
        case 'ready':
            hardwareReady = true;
            el('hardware').textContent = 'WebGPU';
            el('hardware').title = m.adapter;
            el('gpu-dot').classList.add('connected');
            status('Open an image to begin');
            sendView();
            break;
        case 'imageReady':
            currentName = m.name;
            input.width = m.width;
            input.height = m.height;
            el('image-name').textContent = m.name;
            el('dimensions').textContent = `${m.width.toLocaleString()} × ${m.height.toLocaleString()}`;
            el('welcome').hidden = true;
            el('canvas-help').hidden = false;
            input.fit();
            break;
        case 'modelProgress':
            el('progress-text').textContent = m.message;
            if (m.fraction === undefined)
                el<HTMLProgressElement>('progress-bar').removeAttribute('value');
            else
                el<HTMLProgressElement>('progress-bar').value = m.fraction;
            status(m.message);
            break;
        case 'indexProgress':
            el<HTMLProgressElement>('progress-bar').value = m.done / m.total;
            el('progress-text').textContent = `Indexing ${m.done} / ${m.total} tiles · ${(m.elapsed / 1000).toFixed(1)} s`;
            status(`${m.done}/${m.total} tiles · ${(m.done / (m.elapsed / 1000)).toFixed(1)} tiles/s`);
            break;
        case 'fieldReady':
            ready = true;
            query.disabled = false;
            el('progress').hidden = true;
            el<HTMLButtonElement>('find-similar').disabled = !rect;
            el('encoder-name').textContent = `FP16 · ${m.encoder}`;
            status(`${m.cached ? 'Reopened cached field' : 'Index ready'} · ${m.header.gridWidth} × ${m.header.gridHeight} cells · ${m.saved ? 'Saved locally' : 'Unsaved session'}`);
            query.focus();
            break;
        case 'queryResult':
            if (m.queryId !== queryId)
                return;
            candidateList = m.candidates;
            renderCandidates();
            el('query-time').textContent = `${Math.round(m.latency)} ms`;
            status(`${m.candidates.length} semantic regions · score ${m.range[0].toFixed(3)} to ${m.range[1].toFixed(3)}${m.warning ? ' · ' + m.warning : ''}`);
            break;
        case 'fit':
            input.fit(m.rect);
            break;
        case 'error':
            errorCode = m.code;
            el('progress').hidden = true;
            showError(m.message, m.code === 'DEVICE_LOST' ? 'GPU disconnected' : 'Setup or processing error');
            status('Action needed');
            if (m.code === 'DEVICE_LOST' || m.code === 'GPU_VALIDATION') {
                hardwareReady = false;
                ready = false;
                query.disabled = true;
                el('gpu-dot').classList.remove('connected');
            }
            break;
        case 'cancelled':
            el('progress').hidden = true;
            status('Indexing cancelled. Reopen the image to start again.');
            break;
        case 'closed':
            ready = false;
            query.disabled = true;
            break;
        case 'notice':
            el('notice').hidden = false;
            el('notice').textContent = m.message;
            break;
        case 'library': {
            el('storage-use').textContent = `${(m.bytes / 1024 ** 2).toFixed(1)} MiB used on this origin`;
            const library = el('library');
            library.replaceChildren();
            for (const image of m.images) {
                const row = document.createElement('div');
                row.className = 'library-row';
                const open = document.createElement('button');
                open.textContent = image.name;
                open.title = `Reopen ${image.width} × ${image.height}`;
                open.onclick = () => load({ hash: image.hash });
                const remove = document.createElement('button');
                remove.textContent = 'Delete';
                remove.setAttribute('aria-label', `Delete local copy and indexes for ${image.name}`);
                remove.onclick = () => post({ type: 'deleteImage', hash: image.hash, requestId: ++requestId });
                row.append(open, remove);
                library.append(row);
            }
            break;
        }
    }
};
worker.onerror = e => { showError(e.message || 'Engine worker failed to start. Check the browser console.'); status('Engine error'); };
window.addEventListener('keydown', e => { if (e.key === 'Escape') {
    input.selecting = false;
    setMode('text');
} if ((e.ctrlKey || e.metaKey) && e.key === 'f') {
    e.preventDefault();
    query.focus();
} if (e.key === 'f' && !(e.target instanceof HTMLInputElement))
    input.fit(); });
try {
    const canvas = el<HTMLCanvasElement>('canvas').transferControlToOffscreen();
    worker.postMessage({ type: 'init', canvas, width: viewport.clientWidth, height: viewport.clientHeight, dpr: devicePixelRatio, requestId: ++requestId } satisfies Command, [canvas]);
}
catch (error) {
    showError(`OffscreenCanvas is required. ${error instanceof Error ? error.message : ''}`);
}
new ResizeObserver(() => sendView()).observe(viewport);
window.addEventListener('resize', sendView);
// Exposed only as read-only diagnostics for local manual/browser acceptance checks.
Object.defineProperty(window, 'semanticLensStatus', { get: () => ({ generation, ready, hardwareReady, errorCode, candidates: candidateList.length }) });
