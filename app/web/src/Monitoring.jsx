import React, { useState } from "react";
import { api, label, pct, useApi, when } from "./lib.jsx";

const NAMES = {
  image_mmd: ["Images", "Distance between recent images and validation images (MMD)"], age_psi: ["Age", "PSI"], sex_psi: ["Sex", "PSI"], view_psi: ["View", "PSI"], followup_psi: ["Earlier X-rays", "PSI"],
  prediction_psi: ["Predictions", "PSI of the highest probability"], missing_image_rate: ["Missing images", "Share of requests"], missing_clinical_rate: ["Missing clinical data", "Share of requests"], error_rate: ["Refused or failed", "Share of requests"],
};

function Checks({ rep }) {
  return <div className="scroll free"><table><thead><tr><th>Check</th><th>Measure</th><th>Value</th><th>Alert level</th><th>Status</th></tr></thead><tbody>{rep.checks.map((c) => (
    <tr key={c.name}><td>{NAMES[c.name][0]}</td><td>{NAMES[c.name][1]}</td><td>{c.value.toFixed(3)}</td><td>{c.limit.toFixed(3)}</td>
      <td className={c.alert ? "error" : ""}>{c.alert ? "Alert" : rep.ready ? "Normal" : "Waiting for data"}</td></tr>))}</tbody></table></div>;
}

function DriftChart({ r }) {
  const v = r.windows.map((w) => { const c = w.checks.find((q) => q.name === "image_mmd"); return { ...w, ratio: c.value / c.limit }; });
  const max = Math.max(...v.map((w) => w.ratio), 1.5), W = 640, H = 210, x = (i) => 50 + i * (W - 70) / (v.length - 1), y = (q) => 170 - 150 * q / max;
  return <svg viewBox={`0 0 ${W} ${H}`} role="img" aria-label="Image drift in each window compared with the alert level" className="chart">
    <line x1="40" x2={W - 10} y1={y(1)} y2={y(1)} className="limit" /><text x={W - 10} y={y(1) - 5} textAnchor="end">alert level</text>
    <polyline points={v.map((w, i) => `${x(i)},${y(w.ratio)}`).join(" ")} />
    {v.map((w, i) => <g key={i}><circle cx={x(i)} cy={y(w.ratio)} r="5" className={w.ratio > 1 ? "bad" : ""} /><text x={x(i)} y="188" textAnchor="middle">{pct(w.brightness)}</text></g>)}
    <text x={W / 2} y="206" textAnchor="middle">Image brightness in each window of {r.window_size} requests</text>
  </svg>;
}

export default function Monitoring() {
  const { data, error } = useApi("/api/monitoring", 10000);
  const [poll, setPoll] = useState(4000);
  const jobs = useApi("/api/jobs", poll);
  const [err, setErr] = useState("");
  const active = (jobs.data || []).find((j) => ["queued", "running"].includes(j.status));
  const demo = (jobs.data || []).find((j) => j.kind === "drift");
  const run = async () => { setErr(""); setPoll(1000); try { await api("/api/drift-demo", { method: "POST" }); jobs.reload(); } catch (e) { setErr(e.message); } };
  const cur = data?.current;
  const max = Math.max(...(data?.days || []).map((d) => d.requests), 1);
  return (
    <div className="page">
      <header><h1>Monitoring</h1><p>What the service has received since it started logging, and whether it still looks like the data the model knows.</p></header>
      {error && <p className="error">{error}</p>}
      {data && <>
        <section className="card">
          <div className="stats"><div><b>{data.total.toLocaleString()}</b><span>Requests</span></div>
            <div><b>{data.latency ? `${Math.round(data.latency.p50)} ms` : "None yet"}</b><span>Median response time</span></div>
            <div><b>{data.latency ? `${Math.round(data.latency.p95)} ms` : "None yet"}</b><span>95th percentile</span></div>
            <div><b>{cur.feedback?.auc != null ? cur.feedback.auc.toFixed(3) : "Unknown"}</b><span>{cur.feedback ? `Real AUC, from ${cur.feedback.n} recorded ${cur.feedback.n === 1 ? "diagnosis" : "diagnoses"}` : "Real AUC, no diagnosis recorded"}</span></div></div>
          {data.days.length > 0 && <><h3>Requests per day</h3><div className="days">{data.days.map((d) => <div key={d.day} title={`${d.day}: ${d.requests} requests, ${d.errors} errors`}><b>{d.requests}</b><i style={{ height: 90 * d.requests / max }} /><span>{d.day.slice(5)}</span></div>)}</div></>}
        </section>
        <section className="card"><h2>Drift, last {data.window} requests</h2>
          {cur.alert && <p className="warn">At least one check is over its alert level. Look at the recent inputs, then add labelled X-rays and retrain.</p>}
          {!cur.ready && <p className="note">{data.min_window} successful requests are needed before alerts are raised.</p>}
          {cur.checks.length ? <Checks rep={cur} /> : <p className="hint">Make a prediction to start the log.</p>}
        </section>
        {data.recent.length > 0 && <section className="card"><h2>Recent requests</h2>
          <div className="scroll free"><table><thead><tr><th>Time</th><th>Inputs</th><th>Age group</th><th>Prediction</th><th>Confidence</th><th>Time taken</th><th>Version</th></tr></thead><tbody>{data.recent.map((r) => (
            <tr key={r.id}><td>{when(r.ts)}</td><td>{r.status !== 200 ? `Refused (${r.status})` : [r.has_image && "image", r.has_clinical && "clinical"].filter(Boolean).join(" + ")}</td><td>{r.age_band || ""}</td><td>{r.prediction ? label(r.prediction) : ""}</td><td>{r.confidence != null ? pct(r.confidence) : ""}</td><td>{Math.round(r.latency_ms)} ms</td><td>{r.version}</td></tr>))}</tbody></table></div>
          <p className="hint">The log keeps no image, file name or exact age. Entries are deleted after 90 days.</p></section>}
      </>}
      <section className="card"><h2>Drift simulation</h2>
        <p>Sends 1,000 requests built from validation X-rays, which get darker and darker as if the X-ray machine were failing, to check that the alert goes off. These requests are kept apart from the real ones.</p>
        <button disabled={!!active} onClick={run}>Run the simulation</button>
        {active && <div className="progress" role="status"><progress value={active.progress} max="1" /><span>{active.kind === "drift" ? active.message : "A retraining is running"}</span></div>}
        {err && <p className="error">{err}</p>}
        {demo?.status === "failed" && <p className="error">{demo.message}</p>}
        {demo?.status === "done" && <><h3>Image drift</h3><DriftChart r={demo.result} />
          <p>{demo.result.first_alert ? `First alert in window ${demo.result.first_alert}, at ${pct(demo.result.windows[demo.result.first_alert - 1].brightness)} brightness, from: ${demo.result.windows[demo.result.first_alert - 1].checks.filter((c) => c.alert).map((c) => NAMES[c.name][0].toLowerCase()).join(", ")}.` : "No alert was raised."} False alarms on normal windows: {demo.result.false_alarms} of 4.</p></>}
      </section>
    </div>
  );
}
