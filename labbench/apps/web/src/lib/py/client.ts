/// Client for the Pyodide web worker. One shared interpreter; runs are queued one at a time.
/// pyStop() terminates the worker (the only reliable way to stop runaway Python); the next call starts a fresh one.
type Reply = { id: number; ok: boolean; value?: unknown; stdout: string; images: string[]; error?: string };
export class PyError extends Error {
  stdout: string;
  constructor(message: string, stdout = "") {
    super(message);
    this.stdout = stdout;
  }
}

let worker: Worker | null = null;
let seq = 0;
const pending = new Map<number, { resolve: (r: Reply) => void; reject: (e: Error) => void }>();

function get(): Worker {
  if (worker) return worker;
  const w = new Worker(new URL("./pyodide.worker.ts", import.meta.url), { type: "module" });
  w.onmessage = (ev: MessageEvent<Reply>) => {
    const p = pending.get(ev.data.id);
    if (!p) return;
    pending.delete(ev.data.id);
    p.resolve(ev.data);
  };
  w.onerror = (ev) => {
    const err = new Error("The Python worker crashed: " + (ev.message || "unknown error"));
    pending.forEach((p) => p.reject(err));
    pending.clear();
    worker = null;
  };
  worker = w;
  return w;
}

function send(type: "boot" | "exec", code?: string, figs = false): Promise<Reply> {
  const id = ++seq;
  return new Promise<Reply>((resolve, reject) => {
    pending.set(id, { resolve, reject });
    get().postMessage({ id, type, code, figs });
  });
}

/** Downloads and starts Python (first use only). Resolves when ready. */
export async function pyReady(): Promise<void> {
  const r = await send("boot");
  if (!r.ok) throw new PyError(r.error ?? "Python failed to start");
}

/** Runs Python in the worker. Returns the value of the last expression (if a plain string/number), printed output and any matplotlib figures. */
export async function pyExec(code: string, opts: { figs?: boolean } = {}): Promise<{ value: unknown; stdout: string; images: string[] }> {
  const r = await send("exec", code, !!opts.figs);
  if (!r.ok) throw new PyError(r.error ?? "Python error", r.stdout);
  return { value: r.value, stdout: r.stdout, images: r.images };
}

/** Stops whatever is running by discarding the interpreter. Python restarts (and re-downloads from cache) on the next run. */
export function pyStop() {
  worker?.terminate();
  worker = null;
  const err = new PyError("Stopped. The Python session was restarted, so earlier variables are gone.");
  pending.forEach((p) => p.reject(err));
  pending.clear();
}
