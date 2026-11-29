/// Web worker that hosts Pyodide, so long-running Python never freezes the page.
/// Protocol: client posts {id, code, figs}; worker replies {id, ok, value?, stdout, images, error?}.
const PYODIDE_URL = "https://cdn.jsdelivr.net/pyodide/v0.26.4/full/";
const ctx = self as any;

const GRAB_FIGS = `
import sys as _sys, io as _io, base64 as _b64
_imgs = []
if 'matplotlib.pyplot' in _sys.modules:
    import matplotlib.pyplot as _plt
    for _n in _plt.get_fignums():
        _buf = _io.BytesIO()
        _plt.figure(_n).savefig(_buf, format='png', dpi=90, bbox_inches='tight')
        _imgs.append(_b64.b64encode(_buf.getvalue()).decode())
    _plt.close('all')
_imgs
`;

let pyPromise: Promise<any> | null = null;
function boot() {
  if (!pyPromise) {
    pyPromise = (async () => {
      const mod: any = await import(/* @vite-ignore */ PYODIDE_URL + "pyodide.mjs");
      const py = await mod.loadPyodide({ indexURL: PYODIDE_URL });
      await py.loadPackage("numpy");
      await py.runPythonAsync("import os; os.environ['MPLBACKEND']='AGG'");
      return py;
    })().catch((e) => {
      pyPromise = null;
      throw new Error("Could not download the Python runtime. It needs internet on first use. (" + String(e?.message ?? e).slice(0, 120) + ")");
    });
  }
  return pyPromise;
}

const toPlain = (v: any): any => {
  if (v && typeof v.toJs === "function") {
    const out = v.toJs();
    v.destroy?.();
    return out;
  }
  return v;
};

let queue: Promise<void> = Promise.resolve();
ctx.onmessage = (ev: MessageEvent) => {
  const { id, type, code, figs } = ev.data as { id: number; type: "boot" | "exec"; code?: string; figs?: boolean };
  queue = queue.then(async () => {
    const lines: string[] = [];
    try {
      const py = await boot();
      if (type === "boot") {
        ctx.postMessage({ id, ok: true, stdout: "", images: [] });
        return;
      }
      py.setStdout({ batched: (t: string) => lines.push(t) });
      py.setStderr({ batched: (t: string) => lines.push(t) });
      await py.loadPackagesFromImports(code!);
      const value = toPlain(await py.runPythonAsync(code!));
      const images: string[] = figs ? toPlain(await py.runPythonAsync(GRAB_FIGS)) ?? [] : [];
      ctx.postMessage({ id, ok: true, value: typeof value === "object" && value !== null ? undefined : value, stdout: lines.join("\n"), images });
    } catch (e: any) {
      ctx.postMessage({ id, ok: false, error: String(e?.message ?? e), stdout: lines.join("\n"), images: [] });
    }
  });
};
