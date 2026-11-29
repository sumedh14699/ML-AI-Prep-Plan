import { useState } from "react";
import { Link } from "react-router-dom";
import { useProgress } from "../store";

const QS = [
  { area: "Python & math", q: "What does len([3, 1, 4]) return in Python?", o: ["3", "4", "8", "An error"], a: 0 },
  { area: "Python & math", q: "The slope (derivative) of f(x) = x² at x = 3 is:", o: ["3", "6", "9", "2"], a: 1 },
  { area: "Classical ML", q: "Your model scores 99% on training data and 60% on test data. This is:", o: ["Underfitting", "Overfitting", "Data leakage", "A perfect model"], a: 1 },
  { area: "Classical ML", q: "Best first choice for a 50,000-row table predicting churn (yes/no)?", o: ["A large transformer", "Gradient-boosted trees", "k-means", "A GAN"], a: 1 },
  { area: "Deep learning", q: "Backpropagation is used to:", o: ["Collect data", "Compute gradients for every weight", "Choose the learning rate", "Split the data"], a: 1 },
  { area: "Deep learning", q: "In a transformer, attention weights come from:", o: ["Random numbers", "Similarity of queries and keys", "Word frequency", "The loss function"], a: 1 },
  { area: "AI apps", q: "RAG helps an LLM mainly by:", o: ["Making it faster", "Giving it relevant documents at question time", "Shrinking the model", "Training it on new data"], a: 1 },
  { area: "AI apps", q: "Temperature 0 in sampling makes output:", o: ["Random", "Nearly deterministic (most likely token)", "Longer", "Translated"], a: 1 },
  { area: "IoT", q: "A 5 V supply, a red LED (2 V) and a 200 Ω resistor give a current of about:", o: ["25 mA", "15 mA", "2.5 mA", "1 A"], a: 1 },
  { area: "IoT", q: "MQTT is best described as:", o: ["A database", "A publish/subscribe messaging protocol", "A microcontroller", "A sensor type"], a: 1 },
];
const START: Record<string, { lesson: string; label: string }> = {
  "Python & math": { lesson: "python-basics", label: "Track 0: Foundations" },
  "Classical ML": { lesson: "what-is-ml", label: "Track 1: Classical ML" },
  "Deep learning": { lesson: "perceptron", label: "Track 2: Deep Learning" },
  "AI apps": { lesson: "local-chatbot", label: "Track 4: AI Applications" },
  IoT: { lesson: "materials-semiconductors", label: "Track 5: IoT" },
};

export function Placement() {
  const [ans, setAns] = useState<Record<number, number>>({});
  const setPlacement = useProgress((s) => s.setPlacement);
  const done = Object.keys(ans).length === QS.length;
  const areas = [...new Set(QS.map((q) => q.area))];
  const score = Object.fromEntries(areas.map((a) => [a, QS.map((q, i) => (q.area === a ? (ans[i] === q.a ? 1 : 0) : 0)).reduce((x: number, y: number) => x + y, 0) / QS.filter((q) => q.area === a).length]));
  return (
    <main className="page">
      <h1>Placement quiz</h1>
      <p className="muted">Ten quick questions. Guessing is fine: the goal is to find where to start, not to pass.</p>
      {QS.map((q, i) => (
        <fieldset key={i} className="block quiz">
          <legend>
            <span className="tag">{q.area}</span>
          </legend>
          <p>{q.q}</p>
          {q.o.map((o, j) => (
            <button key={j} className={"opt " + (ans[i] === j ? (done ? (j === q.a ? "right" : "wrong") : "picked") : done && j === q.a ? "right" : "")} onClick={() => !done && setAns({ ...ans, [i]: j })}>
              {o}
            </button>
          ))}
        </fieldset>
      ))}
      {done && (
        <section className="block">
          <h3>Your starting points</h3>
          <ul>
            {areas.map((a) => (
              <li key={a}>
                <b>{a}</b>: {Math.round(score[a] * 100)}% →{" "}
                {score[a] < 1 ? (
                  <>
                    start at <Link to={`/lesson/${START[a].lesson}`}>{START[a].label}</Link>
                  </>
                ) : (
                  <>you can skim {START[a].label} and jump to the later lessons</>
                )}
              </li>
            ))}
          </ul>
          <p className="small">Suggested order: Foundations (as needed) → Classical ML → Deep Learning → Training Craft → AI Applications. The IoT track is independent and can run in parallel.</p>
          <div className="row">
            <button className="primary" onClick={() => setPlacement(score)}>
              Save result
            </button>
            <button onClick={() => setAns({})}>Retake</button>
          </div>
        </section>
      )}
    </main>
  );
}
