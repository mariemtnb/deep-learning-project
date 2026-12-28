import React, { useEffect, useState } from "react";
import { createRoot } from "react-dom/client";
import Datasets from "./Datasets.jsx";
import Monitoring from "./Monitoring.jsx";
import Predict from "./Predict.jsx";
import Train from "./Train.jsx";
import { useApi } from "./lib.jsx";
import "./style.css";

const GROUPS = [
  ["Use the model", [["predict", "Predict"], ["train", "Training X-rays"], ["monitoring", "Monitoring"]]],
  ["Data", [["datasets", "Datasets"]]],
  ["Project", [["page/evaluation", "Final evaluation"], ["page/results", "First models"], ["page/report", "Data report"]]],
];
const read = () => window.location.hash.slice(2) || "predict";

function App() {
  const [view, setView] = useState(read);
  const { data: info, error, reload } = useApi("/model-info", 15000);
  useEffect(() => {
    const f = () => { setView(read()); window.scrollTo(0, 0); };
    window.addEventListener("hashchange", f);
    return () => window.removeEventListener("hashchange", f);
  }, []);
  return (
    <div className="shell">
      <nav>
        <b className="brand">Chest X-ray project</b>
        {GROUPS.map(([g, items]) => <div key={g}><p>{g}</p>{items.map(([k, t]) => <a key={k} href={`#/${k}`} aria-current={view === k ? "page" : undefined}>{t}</a>)}</div>)}
        <small>{info ? `Model version ${info.version}, test AUC ${info.metrics.auc.toFixed(3)}` : error || "Loading the model"}</small>
      </nav>
      <main>
        {view === "train" ? <Train info={info} onModel={reload} /> : view === "monitoring" ? <Monitoring /> : view === "datasets" ? <Datasets />
          : view.startsWith("page/") ? <iframe title={view.slice(5)} key={view} src={`/pages/${view.slice(5)}`} /> : <Predict info={info} />}
      </main>
    </div>
  );
}

createRoot(document.getElementById("root")).render(<App />);
