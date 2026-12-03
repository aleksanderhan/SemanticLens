// Serialize inference and image ownership; pointer/view updates never enter this queue.
export class Scheduler {
    private tail: Promise<unknown> = Promise.resolve();
    enqueue(task: () => Promise<void>, failed: (error: unknown) => void) {
        this.tail = this.tail.then(task).catch(failed);
    }
}
