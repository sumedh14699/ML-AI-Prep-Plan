import { useState } from "react";
import { Link, useLocation } from "react-router-dom";
import { GLOSSARY } from "../data/glossary";
import { getLesson } from "../lessons";

export function Glossary() {
  const loc = useLocation();
  const [q, setQ] = useState(new URLSearchParams(loc.search).get("q") ?? "");
  const list = GLOSSARY.filter((g) => (g.term + " " + g.def).toLowerCase().includes(q.toLowerCase())).sort((a, b) => a.term.localeCompare(b.term));
  return (
    <main className="page">
      <h1>Glossary</h1>
      <input className="filter" placeholder="Filter terms…" value={q} onChange={(e) => setQ(e.target.value)} aria-label="Filter terms" />
      <dl className="glossary">
        {list.map((g) => {
          const l = g.lesson ? getLesson(g.lesson) : undefined;
          return (
            <div key={g.term}>
              <dt>{g.term}</dt>
              <dd>
                {g.def}{" "}
                {l && (
                  <Link to={`/lesson/${l.meta.id}`} className="chiplink">
                    see: {l.meta.title}
                  </Link>
                )}
              </dd>
            </div>
          );
        })}
      </dl>
    </main>
  );
}
