import { useEffect, useState } from "react";

interface Item { id: string; text: string }
const slug = (s: string) => s.toLowerCase().replace(/[^a-z0-9]+/g, "-").replace(/^-|-$/g, "").slice(0, 60) || "section";

/** "On this page": lists the lesson's section headings, highlights the one being read, and jumps to a section on click. */
export function Toc({ lessonId }: { lessonId: string }) {
  const [items, setItems] = useState<Item[]>([]);
  const [current, setCurrent] = useState("");

  useEffect(() => {
    const root = document.querySelector("main.lesson");
    if (!root) return;
    let t: number | undefined;
    const scan = () => {
      const seen = new Set<string>();
      const hs = [...root.querySelectorAll<HTMLElement>("h2")];
      const found = hs.map((h, i) => {
        let id = h.id || slug(h.textContent ?? "") || "s" + i;
        while (seen.has(id)) id += "-" + i;
        seen.add(id);
        h.id = id;
        return { id, text: (h.textContent ?? "").replace(/^\d+\.\s*/, "") };
      });
      setItems((prev) => (prev.length === found.length && prev.every((p, i) => p.id === found[i].id) ? prev : found));
    };
    const debounced = () => { window.clearTimeout(t); t = window.setTimeout(scan, 150); };
    scan();
    const mo = new MutationObserver(debounced);
    mo.observe(root, { childList: true, subtree: true });
    return () => { mo.disconnect(); window.clearTimeout(t); };
  }, [lessonId]);

  // The current section is the last heading that has scrolled past the top of the viewport (just under the sticky header).
  useEffect(() => {
    if (!items.length) return;
    let raf = 0;
    const update = () => {
      raf = 0;
      let cur = items[0].id;
      for (const i of items) {
        const el = document.getElementById(i.id);
        if (el && el.getBoundingClientRect().top <= 120) cur = i.id;
      }
      const atEnd = window.innerHeight + window.scrollY >= document.documentElement.scrollHeight - 4;
      setCurrent(atEnd ? items[items.length - 1].id : cur);
    };
    const onScroll = () => { if (!raf) raf = requestAnimationFrame(update); };
    update();
    window.addEventListener("scroll", onScroll, { passive: true });
    window.addEventListener("resize", onScroll);
    return () => { window.removeEventListener("scroll", onScroll); window.removeEventListener("resize", onScroll); if (raf) cancelAnimationFrame(raf); };
  }, [items]);

  if (items.length < 3) return null;
  return (
    <nav className="toc" aria-label="On this page">
      <b>On this page</b>
      <ol>
        {items.map((i) => (
          <li key={i.id}>
            <a
              href={"#" + i.id}
              className={current === i.id ? "on" : ""}
              onClick={(e) => {
                e.preventDefault();
                document.getElementById(i.id)?.scrollIntoView({ behavior: "smooth", block: "start" });
                setCurrent(i.id);
              }}
            >
              {i.text}
            </a>
          </li>
        ))}
      </ol>
    </nav>
  );
}
