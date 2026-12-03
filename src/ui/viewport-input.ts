import { clampRect, fitRect, screenToSource, type Camera, type Rect } from '../shared/geometry';
export class ViewportInput {
    camera: Camera = { x: 0, y: 0, scale: 1 };
    width = 0;
    height = 0;
    selecting = false;
    private drag?: {
        x: number;
        y: number;
        camera: Camera;
        select: boolean;
    };
    private selection: HTMLDivElement;
    constructor(private viewport: HTMLElement, private changed: (camera: Camera) => void, private selected: (r: Rect) => void) {
        this.selection = document.createElement('div');
        this.selection.className = 'selection';
        this.selection.hidden = true;
        viewport.append(this.selection);
        viewport.addEventListener('wheel', e => {
            if (!this.width)
                return;
            e.preventDefault();
            const p = this.local(e), w = viewport.clientWidth, h = viewport.clientHeight;
            const before = screenToSource(p.x, p.y, this.camera, w, h), scale = Math.max(.01, Math.min(32, this.camera.scale * Math.exp(-e.deltaY * .0015)));
            this.camera = { x: before.x - (p.x - w / 2) / scale, y: before.y - (p.y - h / 2) / scale, scale };
            this.changed(this.camera);
        }, { passive: false });
        viewport.addEventListener('pointerdown', e => {
            if (!this.width || (e.button !== 0 && e.button !== 1) || (e.target as HTMLElement).closest('button'))
                return;
            e.preventDefault();
            viewport.setPointerCapture(e.pointerId);
            const p = this.local(e);
            this.drag = { ...p, camera: { ...this.camera }, select: (this.selecting || e.shiftKey) && e.button === 0 };
            if (this.drag.select) {
                this.selection.hidden = false;
                this.updateSelection(p.x, p.y, p.x, p.y);
            }
            viewport.classList.add('dragging');
        });
        viewport.addEventListener('pointermove', e => {
            if (!this.drag)
                return;
            const p = this.local(e), d = this.drag;
            if (d.select)
                this.updateSelection(d.x, d.y, p.x, p.y);
            else {
                this.camera = { ...d.camera, x: d.camera.x - (p.x - d.x) / d.camera.scale, y: d.camera.y - (p.y - d.y) / d.camera.scale };
                this.changed(this.camera);
            }
        });
        viewport.addEventListener('pointerup', e => {
            const d = this.drag;
            if (!d)
                return;
            const p = this.local(e);
            this.drag = undefined;
            viewport.classList.remove('dragging');
            this.selection.hidden = true;
            if (d.select) {
                const a = screenToSource(d.x, d.y, this.camera, viewport.clientWidth, viewport.clientHeight), b = screenToSource(p.x, p.y, this.camera, viewport.clientWidth, viewport.clientHeight);
                const r = clampRect({ x0: a.x, y0: a.y, x1: b.x, y1: b.y }, this.width, this.height);
                if (r.x1 > r.x0 && r.y1 > r.y0)
                    this.selected(r);
            }
            viewport.releasePointerCapture(e.pointerId);
        });
        viewport.addEventListener('lostpointercapture', () => { this.drag = undefined; this.selection.hidden = true; viewport.classList.remove('dragging'); });
        viewport.addEventListener('dblclick', e => { if (!(e.target as HTMLElement).closest('button'))
            this.fit(); });
    }
    private local(e: MouseEvent) { const r = this.viewport.getBoundingClientRect(); return { x: e.clientX - r.left, y: e.clientY - r.top }; }
    private updateSelection(x: number, y: number, a: number, b: number) { Object.assign(this.selection.style, { left: `${Math.min(x, a)}px`, top: `${Math.min(y, b)}px`, width: `${Math.abs(x - a)}px`, height: `${Math.abs(y - b)}px` }); }
    fit(rect: Rect = { x0: 0, y0: 0, x1: this.width, y1: this.height }) { if (!this.width)
        return; this.camera = fitRect(rect, this.viewport.clientWidth, this.viewport.clientHeight); this.changed(this.camera); }
    zoom(factor: number) { this.camera.scale = Math.max(.01, Math.min(32, this.camera.scale * factor)); this.changed(this.camera); }
}
