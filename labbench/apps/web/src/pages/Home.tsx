import { useEffect } from "react";
import { Link, useLocation } from "react-router-dom";
import { lessons, tracks, getLesson } from "../lessons";
import { useProgress } from "../store";

const TRACK_BLURB: Record<string, string> = {
  "Track 0": "Python, NumPy, vectors, probability and gradients: only what you need, all interactive.",
  "Track 1": "The classic toolbox: regression, trees, boosting, clustering, metrics, and when to use which.",
  "Track 2": "How deep networks really work, from one neuron to transformers, diffusion and RL.",
  "Track 3": "Make models better and smaller: fine-tuning, LoRA, quantization, debugging, ablations, ethics.",
  "Track 4": "Build real local AI apps: chat, RAG, agents, vision, audio, APIs, evaluation, deployment.",
  "Track 5": "From atoms and Ohm's law to microcontrollers, MQTT, TinyML, security and products.",
  "Track 6": "Capstone projects that tie everything together.",
};

export function Home() {
  const { completed, notes, lastLesson, cards, quizBank, runs, recent } = useProgress();
  const loc = useLocation();
  const jump = (t: string) => document.getElementById("track-" + t.split(":")[0].replace(/D/g, ""))?.scrollIntoView({ behavior: "smooth", block: "start" });
  useEffect(() => {
    const t = (loc.state as { track?: string } | null)?.track;
    if (t) setTimeout(() => jump(t), 60);
  }, []);
  const recents = (recent ?? []).map((id) => getLesson(id)).filter((l): l is NonNullable<typeof l> => !!l).slice(0, 5);
  const done = lessons.filter((l) => completed[l.meta.id]).length;
  const next = (lastLesson && !completed[lastLesson] && getLesson(lastLesson)) || lessons.find((l) => !completed[l.meta.id]);
  const due = Object.entries(cards).filter(([k, c]) => quizBank[k] && c.due <= Date.now()).length;
  const exportNotes = () => {
    const md = lessons
      .filter((l) => notes[l.meta.id]?.trim())
      .map((l) => `## ${l.meta.title}\n\n${notes[l.meta.id]}\n`)
      .join("\n");
    const url = URL.createObjectURL(new Blob([`# My LabBench notes\n\n${md || "_No notes yet._"}`], { type: "text/markdown" }));
    const a = document.createElement("a");
    a.href = url;
    a.download = "labbench-notes.md";
    a.click();
    URL.revokeObjectURL(url);
  };
  return (
    <main className="page wide">
      <section className="hero">
        <h1>Learn AI and IoT by building and breaking things</h1>
        <p className="lead">
          {lessons.length} interactive lessons. Each one has a diagram you can click, a playground you can change, code you can run, an experiment to break, a quiz and an idea to extend. Everything runs on your machine.
        </p>
        <div className="row">
          {next && (
            <Link to={`/lesson/${next.meta.id}`} className="btn primary">
              {done ? "Continue" : "Start"}: {next.meta.title} →
            </Link>
          )}
          <Link to="/placement" className="btn">
            Not sure where to start? Take the placement quiz
          </Link>
        </div>
      </section>
      <div className="dash">
        <div className="statbox">
          <small>Lessons complete</small>
          <b>
            {done} / {lessons.length}
          </b>
          <div className="progressbar">
            <span style={{ width: `${(done / lessons.length) * 100}%` }} />
          </div>
        </div>
        <Link to="/flashcards" className="statbox link">
          <small>Flashcards due</small>
          <b>{due}</b>
        </Link>
        <Link to="/experiments" className="statbox link">
          <small>Experiments logged</small>
          <b>{runs.length}</b>
        </Link>
        <button className="statbox link" onClick={exportNotes}>
          <small>Your notes</small>
          <b>Export .md</b>
        </button>
      </div>
      {recents.length > 0 && (
        <section className="recentrow">
          <b>Pick up where you left off</b>
          {recents.map((l) => (
            <Link key={l.meta.id} to={`/lesson/${l.meta.id}`} className="chiplink">{completed[l.meta.id] ? "✓ " : ""}{l.meta.title}</Link>
          ))}
        </section>
      )}
      <nav className="trackjump" aria-label="Jump to a track">
        {tracks.map((t) => {
          const ls = lessons.filter((l) => l.meta.track === t);
          const d = ls.filter((l) => completed[l.meta.id]).length;
          return (
            <button key={t} onClick={() => jump(t)} title={t}>
              <span>{t.split(": ")[0].replace("Track ", "T")}</span> {t.split(": ")[1]?.split(" ")[0]}
              <i style={{ width: `${(d / ls.length) * 100}%` }} />
            </button>
          );
        })}
      </nav>
      {tracks.map((t) => {
        const ls = lessons.filter((l) => l.meta.track === t);
        const d = ls.filter((l) => completed[l.meta.id]).length;
        return (
          <section key={t} id={"track-" + t.split(":")[0].replace(/D/g, "")} className={"track tr-" + t.split(":")[0].replace(/D/g, "")}>
            <div className="trackhead">
              <h2>{t}</h2>
              <span className="muted">
                {d}/{ls.length} done · ~{Math.round(ls.reduce((s, l) => s + l.meta.est_minutes, 0) / 60)} h
              </span>
            </div>
            <p className="muted">{TRACK_BLURB[t.split(":")[0]]}</p>
            <ul className="cards">
              {ls.map((l) => (
                <li key={l.meta.id}>
                  <Link to={`/lesson/${l.meta.id}`} className={completed[l.meta.id] ? "done" : ""}>
                    <b>
                      {completed[l.meta.id] ? "✓ " : ""}
                      {l.meta.title}
                    </b>
                    <small>
                      {l.meta.level} · {l.meta.est_minutes} min{l.meta.tier > 1 ? ` · tier ${l.meta.tier}` : ""}
                    </small>
                  </Link>
                </li>
              ))}
            </ul>
          </section>
        );
      })}
      <p className="muted small">Tier 1 = runs in the browser. Tier 2 = some parts need the local server or Ollama. Tier 3 = optional real hardware (a simulator is always included). Check your setup on the Doctor page.</p>
    </main>
  );
}
