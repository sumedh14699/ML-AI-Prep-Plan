import { Component, useEffect, useMemo, useState, type ReactNode } from "react";
import { HashRouter, NavLink, Route, Routes, useNavigate, Link, useLocation } from "react-router-dom";
import { Home } from "./pages/Home";
import { Lesson } from "./pages/Lesson";
import { Roadmap } from "./pages/Roadmap";
import { DecisionPage } from "./pages/DecisionPage";
import { Experiments } from "./pages/Experiments";
import { Flashcards } from "./pages/Flashcards";
import { Glossary } from "./pages/Glossary";
import { Doctor } from "./pages/Doctor";
import { Placement } from "./pages/Placement";
import { useProgress } from "./store";
import { searchLessons } from "./lessons";
import { GLOSSARY } from "./data/glossary";
import { LessonsMenu } from "./components/nav/LessonsMenu";
import { MoreMenu } from "./components/nav/MoreMenu";
import { getLesson, neighbors } from "./lessons";

const PAGES = [
  { to: "/", label: "Home" },
  { to: "/roadmap", label: "Roadmap" },
  { to: "/decide", label: "Which model?" },
  { to: "/experiments", label: "Experiments" },
  { to: "/flashcards", label: "Flashcards" },
  { to: "/glossary", label: "Glossary" },
  { to: "/placement", label: "Placement quiz" },
  { to: "/doctor", label: "Doctor" },
];

const MORE = [
  { to: "/experiments", label: "Experiments", hint: "your logged runs and ablations" },
  { to: "/glossary", label: "Glossary", hint: "terms, linked to lessons" },
  { to: "/placement", label: "Placement quiz", hint: "find where to start" },
  { to: "/doctor", label: "Doctor", hint: "check Python, server and Ollama" },
];

function Palette({ onClose }: { onClose: () => void }) {
  const [q, setQ] = useState("");
  const [sel, setSel] = useState(0);
  const nav = useNavigate();
  const { recent } = useProgress();
  const results = useMemo(() => {
    const ql = q.toLowerCase();
    const pages = PAGES.filter((p) => p.label.toLowerCase().includes(ql)).map((p) => ({ label: "Page: " + p.label, to: p.to }));
    if (!q.trim()) {
      const rec = (recent ?? []).map((id) => getLesson(id)).filter(Boolean).slice(0, 6).map((l) => ({ label: `Recent: ${l!.meta.title}`, to: `/lesson/${l!.meta.id}` }));
      return [...rec, ...pages].slice(0, 14);
    }
    const ls = searchLessons(q, 10).map((l) => ({ label: `${l.meta.title} · ${l.meta.track.split(":")[0]}`, to: `/lesson/${l.meta.id}` }));
    const gl = q.length > 1 ? GLOSSARY.filter((g) => g.term.toLowerCase().includes(ql)).slice(0, 5).map((g) => ({ label: `Term: ${g.term} — ${g.def.slice(0, 60)}…`, to: g.lesson ? `/lesson/${g.lesson}` : `/glossary?q=${encodeURIComponent(g.term)}` })) : [];
    return [...ls, ...gl, ...pages].slice(0, 16);
  }, [q, recent]);
  const go = (to: string) => {
    nav(to);
    onClose();
  };
  return (
    <div className="palette-bg" onClick={onClose} role="dialog" aria-label="Search">
      <div className="palette" onClick={(e) => e.stopPropagation()}>
        <input
          autoFocus
          placeholder="Search lessons, terms, pages…"
          value={q}
          onChange={(e) => {
            setQ(e.target.value);
            setSel(0);
          }}
          onKeyDown={(e) => {
            if (e.key === "ArrowDown") setSel((s) => Math.min(results.length - 1, s + 1));
            else if (e.key === "ArrowUp") setSel((s) => Math.max(0, s - 1));
            else if (e.key === "Enter" && results[sel]) go(results[sel].to);
            else if (e.key === "Escape") onClose();
          }}
        />
        <ul>
          {results.map((r, i) => (
            <li key={r.to + i} className={i === sel ? "on" : ""} onMouseEnter={() => setSel(i)} onClick={() => go(r.to)}>
              {r.label}
            </li>
          ))}
          {q && !results.length && <li className="muted">No matches</li>}
        </ul>
        <small className="muted">↑↓ move · Enter open · Esc close · / opens search · [ and ] jump to the previous/next lesson</small>
      </div>
    </div>
  );
}

/** Keeps one broken lesson from taking down the whole app; resets when the URL changes. */
class PageBoundary extends Component<{ children: ReactNode }, { err?: string }> {
  state: { err?: string } = {};
  static getDerivedStateFromError(e: Error) {
    return { err: e.message };
  }
  render() {
    return this.state.err ? (
      <main className="page">
        <p className="warnline">This page hit an error: {this.state.err}</p>
        <Link to="/">Back to all lessons</Link>
      </main>
    ) : (
      this.props.children
    );
  }
}
function LessonGuard() {
  const loc = useLocation();
  return (
    <PageBoundary key={loc.pathname}>
      <Lesson />
    </PageBoundary>
  );
}

function Shell() {
  const { theme, setTheme, lastLesson, completed } = useProgress();
  const nav = useNavigate();
  const loc = useLocation();
  const [pal, setPal] = useState(false);
  const [menu, setMenu] = useState(false);
  useEffect(() => {
    const el = document.documentElement;
    if (theme === "system") el.removeAttribute("data-theme");
    else el.setAttribute("data-theme", theme);
  }, [theme]);
  useEffect(() => {
    const h = (e: KeyboardEvent) => {
      if ((e.ctrlKey || e.metaKey) && e.key.toLowerCase() === "k") {
        e.preventDefault();
        setPal((p) => !p);
        return;
      }
      const t = e.target as HTMLElement;
      if (t && (/^(INPUT|TEXTAREA|SELECT)$/.test(t.tagName) || t.isContentEditable) || e.ctrlKey || e.metaKey || e.altKey) return;
      if (e.key === "/") {
        e.preventDefault();
        setPal(true);
      } else if (e.key === "[" || e.key === "]") {
        const id = loc.pathname.startsWith("/lesson/") ? loc.pathname.split("/")[2] : "";
        const n = id ? neighbors(id) : null;
        const to = e.key === "[" ? n?.prev : n?.next;
        if (to) nav("/lesson/" + to.meta.id);
      }
    };
    window.addEventListener("keydown", h);
    return () => window.removeEventListener("keydown", h);
  }, [loc.pathname]);
  const cont = (lastLesson && !completed[lastLesson] && getLesson(lastLesson)) || null;
  return (
    <>
      <header className="top">
        <Link to="/" className="brand">
          LabBench
        </Link>
        <button className="menubtn" onClick={() => setMenu(!menu)} aria-label="Menu">
          ☰
        </button>
        <nav className={menu ? "open" : ""} onClick={() => setMenu(false)}>
          <LessonsMenu />
          {PAGES.slice(1, 4).map((p) => (
            <NavLink key={p.to} to={p.to}>
              {p.label}
            </NavLink>
          ))}
          <MoreMenu items={MORE} />
          <span className="navall">
            {PAGES.slice(4).map((p) => (
              <NavLink key={p.to} to={p.to}>
                {p.label}
              </NavLink>
            ))}
          </span>
        </nav>
        <span className="spacer" />
        {cont && !loc.pathname.endsWith(cont.meta.id) && (
          <Link to={`/lesson/${cont.meta.id}`} className="btn small contbtn" title={`Continue: ${cont.meta.title}`}>
            Continue →
          </Link>
        )}
        <button className="searchbtn" onClick={() => setPal(true)}>
          Search <kbd>Ctrl K</kbd>
        </button>
        <select value={theme} onChange={(e) => setTheme(e.target.value as typeof theme)} aria-label="Theme">
          <option value="system">Auto</option>
          <option value="light">Light</option>
          <option value="dark">Dark</option>
        </select>
      </header>
      {pal && <Palette onClose={() => setPal(false)} />}
      <Routes>
        <Route path="/" element={<Home />} />
        <Route path="/lesson/:id" element={<LessonGuard />} />
        <Route path="/roadmap" element={<Roadmap />} />
        <Route path="/decide" element={<DecisionPage />} />
        <Route path="/experiments" element={<Experiments />} />
        <Route path="/flashcards" element={<Flashcards />} />
        <Route path="/glossary" element={<Glossary />} />
        <Route path="/doctor" element={<Doctor />} />
        <Route path="/placement" element={<Placement />} />
        <Route path="*" element={<main className="page"><p>Page not found. <Link to="/">Home</Link></p></main>} />
      </Routes>
    </>
  );
}

export default function App() {
  return (
    <HashRouter>
      <Shell />
    </HashRouter>
  );
}
