import { useState } from "react";
import { Link } from "react-router-dom";
import { TREE, type DNodeQ, type DRec } from "../../data/decisions";
import { getLesson } from "../../lessons";
import { LabFrame } from "../ui/Controls";

/** Interactive "which model should I use?" flowchart. */
export function DecisionCenterLab() {
  const [path, setPath] = useState<{ node: string; choice?: string }[]>([{ node: "start" }]);
  const cur = TREE[path[path.length - 1].node];
  const isRec = (n: DNodeQ | DRec): n is DRec => "rec" in n;
  return (
    <LabFrame title="Which model should I use?" tag="Decision tree">
      <ol className="dpath">
        {path.slice(0, -1).map((p, i) => (
          <li key={i}>
            <button className="link" onClick={() => setPath(path.slice(0, i + 1))}>
              {(TREE[p.node] as DNodeQ).q}
            </button>{" "}
            → <b>{p.choice}</b>
          </li>
        ))}
      </ol>
      {isRec(cur) ? (
        <div className="drec">
          <h4>Recommended: {cur.rec}</h4>
          <p>
            <b>Why:</b> {cur.why}
          </p>
          <p>
            <b>Try, in this order:</b>
          </p>
          <ol>
            {cur.try.map((t) => (
              <li key={t}>{t}</li>
            ))}
          </ol>
          {cur.avoid && (
            <p className="warnline">
              <b>Avoid:</b> {cur.avoid}
            </p>
          )}
          <p>
            <b>Learn it:</b>{" "}
            {cur.lessons.map((id) => {
              const l = getLesson(id);
              return l ? (
                <Link key={id} to={`/lesson/${id}`} className="chiplink">
                  {l.meta.title}
                </Link>
              ) : null;
            })}
          </p>
          <button onClick={() => setPath([{ node: "start" }])}>Start over</button>
        </div>
      ) : (
        <div>
          <h4>{cur.q}</h4>
          <div className="dopts">
            {cur.options.map((o) => (
              <button
                key={o.label}
                className="opt"
                onClick={() => {
                  const p = [...path];
                  p[p.length - 1] = { ...p[p.length - 1], choice: o.label };
                  setPath([...p, { node: o.next }]);
                }}
              >
                {o.label}
              </button>
            ))}
          </div>
          {path.length > 1 && <button onClick={() => setPath(path.slice(0, -1))}>← Back</button>}
        </div>
      )}
    </LabFrame>
  );
}
