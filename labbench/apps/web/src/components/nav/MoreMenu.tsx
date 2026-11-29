import { useEffect, useRef, useState } from "react";
import { NavLink, useLocation } from "react-router-dom";

/** Small dropdown for the less-used pages, so the header fits on one line. */
export function MoreMenu({ items }: { items: { to: string; label: string; hint?: string }[] }) {
  const [open, setOpen] = useState(false);
  const loc = useLocation();
  const ref = useRef<HTMLDivElement>(null);
  useEffect(() => setOpen(false), [loc.pathname]);
  useEffect(() => {
    if (!open) return;
    const away = (e: MouseEvent) => { if (ref.current && !ref.current.contains(e.target as Node)) setOpen(false); };
    const esc = (e: KeyboardEvent) => { if (e.key === "Escape") setOpen(false); };
    document.addEventListener("mousedown", away);
    document.addEventListener("keydown", esc);
    return () => { document.removeEventListener("mousedown", away); document.removeEventListener("keydown", esc); };
  }, [open]);
  const active = items.some((i) => loc.pathname.startsWith(i.to));
  return (
    <div className="lmenu moremenu" ref={ref}>
      <button className={"lmenu-btn" + (open ? " open" : "") + (active ? " cur" : "")} onClick={() => setOpen(!open)} aria-expanded={open} aria-haspopup="true">
        More <span aria-hidden>▾</span>
      </button>
      {open && (
        <div className="more-panel" role="menu">
          {items.map((i) => (
            <NavLink key={i.to} to={i.to} role="menuitem">
              <b>{i.label}</b>
              {i.hint && <small>{i.hint}</small>}
            </NavLink>
          ))}
        </div>
      )}
    </div>
  );
}
