import { DecisionCenterLab } from "../components/labs/DecisionCenterLab";
import { CompareLab } from "../components/labs/Generic";
import { MODEL_COLUMNS, MODEL_ROWS } from "../data/decisions";
import { Link } from "react-router-dom";

export function DecisionPage() {
  return (
    <main className="page wide">
      <h1>Which model should I use?</h1>
      <p className="lead">Answer a few questions about your problem and get a starting point, with reasons and the lessons that teach it. Then compare the model families side by side.</p>
      <DecisionCenterLab />
      <CompareLab title="Model families at a glance (click a column to sort)" columns={MODEL_COLUMNS} rows={MODEL_ROWS} />
      <section className="block">
        <h3>Rules of thumb that hold almost everywhere</h3>
        <ol>
          <li>Build the dumbest reasonable baseline first (mean, majority class, last value, logistic regression). If a fancy model can't beat it, stop.</li>
          <li>Tabular data → gradient boosting. Images, audio, text → pretrained deep networks. Questions over documents → RAG.</li>
          <li>Less data → simpler model or a pretrained one. More data → more capacity pays off.</li>
          <li>Choose the metric before the model, and validate the way the model will be used (future data, new users, new devices).</li>
          <li>Interpretability, latency, memory and cost are requirements too. A slightly worse model that fits on the device wins.</li>
        </ol>
        <p>
          Hands-on: <Link to="/lesson/decision-center">the Decision Center lesson</Link> runs five models on the same problem.
        </p>
      </section>
    </main>
  );
}
