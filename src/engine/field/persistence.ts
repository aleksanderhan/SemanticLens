import type { FieldHeader } from '../../shared/protocol';
import type { ChunkLayout } from '../../shared/geometry';
export interface SavedChunk extends ChunkLayout {
    features: ArrayBuffer;
    valid: Uint8Array;
}
interface ImageRecord {
    hash: string;
    name: string;
    width: number;
    height: number;
    blob: Blob;
}
const request = <T>(r: IDBRequest<T>) => new Promise<T>((resolve, reject) => { r.onsuccess = () => resolve(r.result); r.onerror = () => reject(r.error); });
const done = (tx: IDBTransaction) => new Promise<void>((resolve, reject) => { tx.oncomplete = () => resolve(); tx.onabort = tx.onerror = () => reject(tx.error || new Error('Storage transaction failed')); });
export class Persistence {
    private db!: IDBDatabase;
    async open() {
        const r = indexedDB.open('semanticlens', 1);
        r.onupgradeneeded = () => { for (const s of ['images', 'headers', 'chunks'])
            r.result.createObjectStore(s); };
        this.db = await request(r);
        const tx = this.db.transaction('headers');
        const completion = done(tx);
        const keys = await request(tx.objectStore('headers').getAllKeys()), headers = await request(tx.objectStore('headers').getAll());
        await completion;
        for (let i = 0; i < keys.length; i++)
            if (!headers[i].complete)
                await this.deleteField(String(keys[i]));
    }
    async image(hash: string) { return request(this.db.transaction('images').objectStore('images').get(hash)) as Promise<ImageRecord | undefined>; }
    async saveImage(image: ImageRecord) { const tx = this.db.transaction('images', 'readwrite'), p = done(tx); tx.objectStore('images').put(image, image.hash); await p; }
    async header(key: string): Promise<FieldHeader | undefined> { return request(this.db.transaction('headers').objectStore('headers').get(key)); }
    async setHeader(key: string, header: FieldHeader) { const tx = this.db.transaction('headers', 'readwrite'), p = done(tx); tx.objectStore('headers').put(header, key); await p; }
    async putChunk(key: string, c: SavedChunk) { const tx = this.db.transaction('chunks', 'readwrite'), p = done(tx); tx.objectStore('chunks').put(c, `${key}:${c.y}:${c.x}`); await p; }
    async chunk(key: string, x: number, y: number): Promise<SavedChunk | undefined> { return request(this.db.transaction('chunks').objectStore('chunks').get(`${key}:${y}:${x}`)); }
    /** A whole-image array stored with the field (the SAM embedding). */
    async putExtra(key: string, name: string, data: ArrayBuffer) { const tx = this.db.transaction('chunks', 'readwrite'), p = done(tx); tx.objectStore('chunks').put(data, `${key}:${name}`); await p; }
    async extra(key: string, name: string): Promise<ArrayBuffer | undefined> { return request(this.db.transaction('chunks').objectStore('chunks').get(`${key}:${name}`)); }
    async deleteField(key: string) {
        const tx = this.db.transaction(['headers', 'chunks'], 'readwrite'), p = done(tx);
        tx.objectStore('headers').delete(key);
        tx.objectStore('chunks').delete(IDBKeyRange.bound(`${key}:`, `${key}:\uffff`));
        await p;
    }
    async deleteImage(hash: string) {
        const keys = await request(this.db.transaction('headers').objectStore('headers').getAllKeys());
        for (const key of keys)
            if (String(key).startsWith(hash + ':'))
                await this.deleteField(String(key));
        const tx = this.db.transaction('images', 'readwrite'), p = done(tx);
        tx.objectStore('images').delete(hash);
        await p;
    }
    async library() {
        // Cursor values hold at most one blob at a time; only metadata leaves the worker.
        const tx = this.db.transaction('images'), p = done(tx), images: Omit<ImageRecord, 'blob'>[] = [];
        const r = tx.objectStore('images').openCursor();
        r.onsuccess = () => { const cursor = r.result; if (!cursor)
            return; const { hash, name, width, height } = cursor.value as ImageRecord; images.push({ hash, name, width, height }); cursor.continue(); };
        await p;
        return { images, bytes: (await navigator.storage.estimate()).usage || 0 };
    }
}
