import { useEffect, useRef, useState } from "react";
import { Link, useLocation } from "react-router-dom";
import { lessons, tracks, getLesson } from "../../lessons";
import { useProgress } from "../../store";

/** "Lessons" mega-menu: every track and lesson in one panel, with progress and the current lesson highlighted. */
export function LessonsMenu() {
  const [open, setOpen] = useState(false);
  const { completed, recent } = useProgress();
  const loc = useLocation();
  const ref = useRef<HTMLDivElement>(null);
  const currentId = loc.pathname.startsWith("/lesson/") ? loc.pathname.split("/")[2] : "";
  useEffect(() => setOpen(false), [loc.pathname]);
  useEffect(() => {
    if (!open) return;
    const away = (e: MouseEvent) => { if (ref.current && !ref.current.contains(e.target as Node)) setOpen(false); };
    const esc = (e: KeyboardEvent) => { if (e.key === "Escape") setOpen(false); };
    document.addEventListener("mousedown", away);
    document.addEventListener("keydown", esc);
    return () => { document.removeEventListener("mousedown", away); document.removeEventListener("keydown", esc); };
  }, [open]);
  const recents = (recent ?? []).map((id) => getLesson(id)).filter(Boolean).slice(0, 5);
  return (
    <div className="lmenu" ref={ref}>
      <button className={"lmenu-btn" + (open ? " open" : "")} onClick={() => setOpen(!open)} aria-expanded={open} aria-haspopup="true">
        Lessons <span aria-hidden>▾</span>
      </button>
      {open && (
        <div className="lmenu-panel" role="menu">
          {recents.length > 0 && (
            <div className="lmenu-recent">
              <b>Recently visited</b>
              {recents.map((l) => (
                <Link key={l!.meta.id} to={`/lesson/${l!.meta.id}`} className="chiplink">{l!.meta.title}</Link>
              ))}
            </div>
          )}
          <div className="lmenu-cols">
            {tracks.map((t) => {
              const ls = lessons.filter((l) => l.meta.track === t);
              const d = ls.filter((l) => completed[l.meta.id]).length;
              const [num, name] = t.split(": ");
              return (
                <section key={t}>
                  <h4>
                    <span>{num}</span> {name}
                    <small>{d}/{ls.length}</small>
                  </h4>
                  <ul>
                    {ls.map((l) => (
                      <li key={l.meta.id}>
                        <Link to={`/lesson/${l.meta.id}`} className={(currentId === l.meta.id ? "cur " : "") + (completed[l.meta.id] ? "done" : "")}>
                          <i aria-hidden>{completed[l.meta.id] ? "✓" : "○"}</i> {l.meta.title}
                        </Link>
                      </li>
                    ))}
                  </ul>
                </section>
              );
            })}
          </div>
        </div>
      )}
    </div>
  );
}
