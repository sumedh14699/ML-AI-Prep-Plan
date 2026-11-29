import { useState } from "react";
import { useProgress } from "../store";
import { Bars } from "../components/ui/Chart";

export function Experiments() {
  const { runs, removeRun } = useProgress();
  const [lab, setLab] = useState("all");
  const [sel, setSel] = useState<Set<string>>(new Set());
  const labs = ["all", ...new Set(runs.map((r) => r.lab))];
  const shown = runs.filter((r) => lab === "all" || r.lab === lab);
  const keys = [...new Set(shown.flatMap((r) => Object.keys(r.config)))];
  const mkeys = [...new Set(shown.flatMap((r) => Object.keys(r.metrics)))];
  const [sortBy, setSortBy] = useState<string>("test_acc");
  const sorted = [...shown].sort((a, b) => (b.metrics[sortBy] ?? -1) - (a.metrics[sortBy] ?? -1));
  const csv = () => {
    const head = ["time", "lab", ...keys, ...mkeys].join(",");
    const body = shown.map((r) => [new Date(r.at).toISOString(), r.lab, ...keys.map((k) => String(r.config[k] ?? "")), ...mkeys.map((k) => String(r.metrics[k] ?? ""))].join(","));
    const url = URL.createObjectURL(new Blob([[head, ...body].join("\n")], { type: "text/csv" }));
    const a = document.createElement("a");
    a.href = url;
    a.download = "labbench-experiments.csv";
    a.click();
    URL.revokeObjectURL(url);
  };
  const compare = sorted.filter((r) => sel.has(r.id));
  return (
    <main className="page wide">
      <h1>Experiment tracker</h1>
      <p className="muted">Every time you press "＋ Log run" in a playground, the configuration and scores land here. Compare runs to learn what actually made a difference. Stored on this device.</p>
      {runs.length === 0 ? (
        <p className="block">No runs yet. Open the Model trainer or the Neural network playground and press "＋ Log run".</p>
      ) : (
        <>
          <div className="row">
            <label className="select">
              <span>Playground</span>
              <select value={lab} onChange={(e) => setLab(e.target.value)}>
                {labs.map((l) => (
                  <option key={l}>{l}</option>
                ))}
              </select>
            </label>
            <label className="select">
              <span>Sort by</span>
              <select value={sortBy} onChange={(e) => setSortBy(e.target.value)}>
                {mkeys.map((k) => (
                  <option key={k}>{k}</option>
                ))}
              </select>
            </label>
            <button onClick={csv}>Export CSV</button>
          </div>
          <div className="tablewrap">
            <table className="compare">
              <thead>
                <tr>
                  <th>compare</th>
                  <th>when</th>
                  {keys.map((k) => (
                    <th key={k}>{k}</th>
                  ))}
                  {mkeys.map((k) => (
                    <th key={k} className="metric">
                      {k}
                    </th>
                  ))}
                  <th />
                </tr>
              </thead>
              <tbody>
                {sorted.map((r) => (
                  <tr key={r.id}>
                    <td>
                      <input
                        type="checkbox"
                        checked={sel.has(r.id)}
                        onChange={(e) => {
                          const s = new Set(sel);
                          e.target.checked ? s.add(r.id) : s.delete(r.id);
                          setSel(s);
                        }}
                        aria-label="Select run for comparison"
                      />
                    </td>
                    <td>{new Date(r.at).toLocaleString()}</td>
                    {keys.map((k) => (
                      <td key={k}>{String(r.config[k] ?? "")}</td>
                    ))}
                    {mkeys.map((k) => (
                      <td key={k} className="metric">
                        {r.metrics[k] !== undefined ? (r.metrics[k] * (k.includes("acc") ? 100 : 1)).toFixed(1) + (k.includes("acc") ? "%" : "") : ""}
                      </td>
                    ))}
                    <td>
                      <button onClick={() => removeRun(r.id)} aria-label="Delete run">
                        ✕
                      </button>
                    </td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
          {compare.length > 1 && (
            <section className="block">
              <h3>Comparing {compare.length} runs on {sortBy}</h3>
              <Bars items={compare.map((r, i) => ({ label: `#${i + 1} ${Object.entries(r.config).filter(([k]) => ["model", "layers", "act", "dataset"].includes(k)).map(([, v]) => v).join(" ")}`, value: r.metrics[sortBy] ?? 0 }))} max={1} />
            </section>
          )}
        </>
      )}
    </main>
  );
}
