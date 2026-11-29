import { useRef, useState } from "react";
import { pyExec, pyReady, pyStop, PyError } from "../lib/py/client";

export const SERVER = "http://127.0.0.1:8765";

/**
 * Editable, runnable Python cell.
 * runtime="browser" uses Pyodide (numpy, pandas, scikit-learn, matplotlib load automatically).
 * runtime="server" sends the code to the local LabBench server (PyTorch, Ollama, etc.).
 */
export function CodeCell({
  code,
  title,
  runtime = "browser",
  predict,
}: {
  code: string;
  title?: string;
  runtime?: "browser" | "server";
  predict?: string;
}) {
  const initial = code.replace(/^\n/, "").replace(/\s+$/, "");
  const [src, setSrc] = useState(initial);
  const [out, setOut] = useState("");
  const [imgs, setImgs] = useState<string[]>([]);
  const [status, setStatus] = useState<"idle" | "loading" | "running" | "error">("idle");
  const [guess, setGuess] = useState("");
  const buf = useRef<string[]>([]);

  async function runBrowser() {
    await pyReady();
    setStatus("running");
    try {
      const r = await pyExec(src, { figs: true });
      if (r.stdout) buf.current.push(r.stdout);
      setImgs(r.images);
    } catch (e) {
      if (e instanceof PyError && e.stdout) buf.current.push(e.stdout);
      throw e;
    }
  }

  async function runServer() {
    setStatus("running");
    let r: Response;
    try {
      r = await fetch(SERVER + "/run", { method: "POST", headers: { "Content-Type": "application/json", "X-LabBench": "1" }, body: JSON.stringify({ code: src }) });
    } catch {
      throw new Error("The local LabBench server is not running. Start it with scripts\\server.ps1, then try again. See the Doctor page.");
    }
    const j = await r.json();
    if (j.stdout) buf.current.push(j.stdout);
    if (j.stderr) buf.current.push(j.stderr);
    setImgs(j.images ?? []);
    if (j.returncode) throw new Error(j.timeout ? "Stopped: time limit reached." : "Exited with an error (see above).");
  }

  async function run() {
    buf.current = [];
    setOut("");
    setImgs([]);
    try {
      setStatus("loading");
      await (runtime === "server" ? runServer() : runBrowser());
      setStatus("idle");
    } catch (e: any) {
      buf.current.push(String(e.message ?? e).split("\n").slice(-8).join("\n"));
      const missing = buf.current.join("\n").match(/No module named '([\w.]+)'/);
      if (missing) {
        const pkg = missing[1].split(".")[0];
        buf.current.push(
          runtime === "server"
            ? `\nThis cell needs the "${pkg}" package on the local server. Install the optional packages with:  .\\scripts\\setup-server.ps1 -Extra  (or: apps\\server\\.venv\\Scripts\\pip install ${pkg})`
            : `\n"${pkg}" isn't available in the in-browser Python. Use the local server for this one.`,
        );
      }
      setStatus("error");
    }
    setOut(buf.current.join("\n"));
  }

  const locked = !!predict && !guess.trim();
  return (
    <figure className="block codecell">
      <figcaption>
        <span className="tag">{runtime === "server" ? "Code · local server" : "Code"}</span> {title ?? "Run it"}
        <span className="spacer" />
        <button
          onClick={() => {
            setSrc(initial);
            setOut("");
            setImgs([]);
            setStatus("idle");
          }}
        >
          Reset
        </button>
        {runtime === "browser" && (status === "loading" || status === "running") && (
          <button onClick={() => pyStop()} title="Stop and restart Python">
            ■ Stop
          </button>
        )}
        <button className="primary" onClick={run} disabled={locked || status === "loading" || status === "running"} title={locked ? "Write a prediction first" : ""}>
          {status === "loading" ? (runtime === "server" ? "Connecting…" : "Loading Python…") : status === "running" ? "Running…" : "▶ Run"}
        </button>
      </figcaption>
      {predict && (
        <div className="row predictrow">
          <span className="tag">Predict</span> {predict}
          <input aria-label="Your prediction" value={guess} onChange={(e) => setGuess(e.target.value)} placeholder="Your guess unlocks Run" />
        </div>
      )}
      <textarea aria-label="Python code" spellCheck={false} value={src} onChange={(e) => setSrc(e.target.value)} rows={Math.min(24, src.split("\n").length + 1)} />
      {out && <pre className={"out " + (status === "error" ? "err" : "")}>{out}</pre>}
      {imgs.map((b, i) => (
        <img key={i} className="plotimg" alt={`Plot ${i + 1} from the code`} src={`data:image/png;base64,${b}`} />
      ))}
    </figure>
  );
}
