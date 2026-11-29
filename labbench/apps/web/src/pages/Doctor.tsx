import { useEffect, useState } from "react";
import { SERVER } from "../components/CodeCell";
import { pyExec } from "../lib/py/client";
import { OLLAMA } from "../lib/ollama";

type Check = { name: string; status: "ok" | "warn" | "bad" | "…"; detail: string; fix?: string };

export function Doctor() {
  const [checks, setChecks] = useState<Check[]>([]);
  const [server, setServer] = useState<Record<string, unknown> | null>(null);
  const [py, setPy] = useState<Check | null>(null);
  const run = async () => {
    const c: Check[] = [];
    const nav = navigator as Navigator & { gpu?: unknown; serial?: unknown; usb?: unknown };
    c.push({ name: "Browser storage", status: (() => { try { localStorage.setItem("lb-test", "1"); localStorage.removeItem("lb-test"); return "ok"; } catch { return "bad"; } })(), detail: "Progress, notes and experiments are saved in this browser.", fix: "Allow site data for localhost." });
    c.push({ name: "WebGPU", status: nav.gpu ? "ok" : "warn", detail: nav.gpu ? "Available for faster in-browser models." : "Not available. Everything still works on CPU.", fix: "Use a recent Chrome or Edge." });
    c.push({ name: "Web Serial (real boards)", status: nav.serial ? "ok" : "warn", detail: nav.serial ? "You can talk to an ESP32/Arduino over USB from the browser." : "Not supported in this browser. Simulators still work.", fix: "Use Chrome or Edge for tier-3 hardware lessons." });
    c.push({ name: "Camera / microphone API", status: typeof navigator.mediaDevices?.getUserMedia === "function" ? "ok" : "warn", detail: "Used by the webcam classifier and spectrogram labs (asks permission first)." });
    c.push({ name: "Web Audio", status: "AudioContext" in window ? "ok" : "warn", detail: "Used by the sound lab." });
    try {
      const r = await fetch(OLLAMA + "/api/tags", { signal: AbortSignal.timeout(2500) });
      const j = await r.json();
      const models: string[] = (j.models ?? []).map((m: { name: string }) => m.name);
      c.push({ name: "Ollama (local LLMs)", status: models.length ? "ok" : "warn", detail: models.length ? `Running with: ${models.join(", ")}` : "Running but no models installed.", fix: "ollama pull llama3.2:1b  (chat) and  ollama pull nomic-embed-text  (RAG embeddings)" });
    } catch {
      c.push({ name: "Ollama (local LLMs)", status: "warn", detail: "Not detected on 127.0.0.1:11434. Needed for chatbot, RAG answers, agents and the tutor.", fix: "Install from ollama.com, then run: ollama pull llama3.2:1b. If it runs but is blocked, set OLLAMA_ORIGINS=* and restart it." });
    }
    try {
      const r = await fetch(SERVER + "/doctor", { signal: AbortSignal.timeout(20000) });
      const j = await r.json();
      setServer(j);
      c.push({ name: "LabBench Python server", status: "ok", detail: `Python ${j.python} at ${SERVER}` });
    } catch {
      setServer(null);
      c.push({ name: "LabBench Python server", status: "warn", detail: "Not running. Needed only for 'Code · local server' cells (PyTorch, real training).", fix: "Install Python 3.11+, then run scripts\\setup-server.ps1 and scripts\\server.ps1" });
    }
    setChecks(c);
  };
  useEffect(() => {
    run();
  }, []);
  const testPy = async () => {
    setPy({ name: "In-browser Python (Pyodide)", status: "…", detail: "Downloading and starting (first time only, ~10 MB)…" });
    const t0 = performance.now();
    try {
      const { value: v } = await pyExec("import sys, numpy; f'Python {sys.version.split()[0]}, NumPy {numpy.__version__}'");
      setPy({ name: "In-browser Python (Pyodide)", status: "ok", detail: `${v} ready in ${((performance.now() - t0) / 1000).toFixed(1)} s` });
    } catch (e: any) {
      setPy({ name: "In-browser Python (Pyodide)", status: "bad", detail: String(e.message), fix: "Needs internet once to download from cdn.jsdelivr.net; then the browser caches it." });
    }
  };
  const all = py ? [py, ...checks] : checks;
  return (
    <main className="page">
      <h1>Environment doctor</h1>
      <p className="muted">Checks what this machine can run. Tier 1 lessons only need a browser. Ollama and the Python server unlock tier 2.</p>
      <div className="row">
        <button className="primary" onClick={run}>
          Re-check
        </button>
        <button onClick={testPy}>Test in-browser Python</button>
      </div>
      <table className="compare doctor">
        <tbody>
          {all.map((c) => (
            <tr key={c.name}>
              <td>{c.status === "ok" ? "✅" : c.status === "warn" ? "⚠️" : c.status === "bad" ? "❌" : "⏳"}</td>
              <td>
                <b>{c.name}</b>
                <div className="small">{c.detail}</div>
                {c.status !== "ok" && c.fix && <code className="small">{c.fix}</code>}
              </td>
            </tr>
          ))}
        </tbody>
      </table>
      {server && (
        <section className="block">
          <h3>Python server details</h3>
          <pre className="out small">{JSON.stringify(server, null, 2)}</pre>
        </section>
      )}
    </main>
  );
}
