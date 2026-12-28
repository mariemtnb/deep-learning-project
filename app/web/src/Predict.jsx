import React, { useEffect, useRef, useState } from "react";
import { api, ClinicalFields, emptyClinical, FindingChecks, ImagePicker, label, pct, sendJson, useApi } from "./lib.jsx";

function Overlay({ file, heatmap }) {
  const [show, setShow] = useState(true);
  const [url, setUrl] = useState("");
  const canvas = useRef();
  useEffect(() => {
    const u = URL.createObjectURL(file);
    setUrl(u);
    return () => URL.revokeObjectURL(u);
  }, [file]);
  useEffect(() => {
    if (!heatmap || !canvas.current) return;
    const n = heatmap.length, c = canvas.current;
    c.width = c.height = n;
    const ctx = c.getContext("2d"), img = ctx.createImageData(n, n);
    heatmap.flat().forEach((v, i) => img.data.set([255, Math.round(190 - 150 * v), 30, Math.round(190 * v)], 4 * i));
    ctx.putImageData(img, 0, 0);
  }, [heatmap]);
  return (
    <figure className="overlay">
      <div><img src={url} alt="X-ray" />{heatmap && <canvas ref={canvas} hidden={!show} />}</div>
      <label className="inline"><input type="checkbox" checked={show} onChange={(e) => setShow(e.target.checked)} />Show where the model looked</label>
    </figure>
  );
}

function Signed({ rows }) {
  const max = Math.max(...rows.map(([, v]) => Math.abs(v)), 0.05);
  return <div className="signed">{rows.map(([k, v]) => (
    <div key={k}><span>{k}</span><i><b className={v > 0 ? "up" : "down"} style={{ width: `${50 * Math.abs(v) / max}%`, [v > 0 ? "left" : "right"]: "50%" }} /></i>
      <em>{Math.abs(v) < 0.005 ? "none" : `${v > 0 ? "+" : "−"}${Math.abs(v).toFixed(2)}`}</em></div>
  ))}</div>;
}

function Feedback({ id, classes }) {
  const [open, setOpen] = useState(false);
  const [labels, setLabels] = useState([]);
  const [msg, setMsg] = useState("");
  if (msg === "ok") return <p className="hint">Saved. The Monitoring page uses it to measure real accuracy.</p>;
  if (!open) return <p className="hint">Know the true diagnosis? <button className="link" onClick={() => setOpen(true)}>Record it</button></p>;
  return <div className="feedback"><h3>True findings (leave all unticked if the X-ray was normal)</h3>
    <FindingChecks classes={classes} value={labels} onChange={setLabels} />
    <button onClick={() => sendJson("/api/feedback", { request_id: id, labels }).then(() => setMsg("ok")).catch((e) => setMsg(e.message))}>Save true diagnosis</button>
    {msg && <p className="error">{msg}</p>}</div>;
}

export default function Predict({ info }) {
  const examples = useApi("/examples/examples.json").data || [];
  const [file, setFile] = useState(null);
  const [useClinic, setUseClinic] = useState(true);
  const [clinical, setClinical] = useState(emptyClinical);
  const [truth, setTruth] = useState(null);
  const [res, setRes] = useState(null);
  const [sent, setSent] = useState(null);
  const [exp, setExp] = useState(null);
  const [busy, setBusy] = useState(false);
  const [error, setError] = useState("");
  const turn = useRef(0);

  const form = (s) => {
    const f = new FormData();
    if (s.file) f.append("image", s.file);
    if (s.clinical) Object.entries(s.clinical).forEach(([k, v]) => v !== "" && f.append(k, v));
    return f;
  };
  const explain = async (s, finding) => {
    const n = ++turn.current;
    setExp(null);
    const f = form(s);
    f.append("finding", finding);
    try {
      const r = await api("/explain", { method: "POST", body: f });
      if (n === turn.current) setExp(r);
    } catch (e) { if (n === turn.current) setError(e.message); }
  };
  const run = async (s) => {
    setBusy(true); setError(""); setRes(null); setExp(null); turn.current++;
    try {
      const r = await api("/predict", { method: "POST", body: form(s) });
      setSent(s); setRes(r);
      explain(s, r.prediction === "No Finding" ? [...r.findings].sort((a, b) => b.probability / b.threshold - a.probability / a.threshold)[0].name : r.prediction);
    } catch (e) { setError(e.message); }
    setBusy(false);
  };
  const submit = (e) => { e.preventDefault(); run({ file, clinical: useClinic ? clinical : null, truth }); };
  const tryExample = async (x) => {
    const blob = await (await fetch(`/examples/${x.file}`)).blob();
    const f = new File([blob], x.file, { type: blob.type });
    const c = { age: String(x.age), sex: x.sex, view: x.view, followup: String(x.followup) };
    setFile(f); setClinical(c); setUseClinic(true); setTruth(x.labels);
    run({ file: f, clinical: c, truth: x.labels });
  };
  const sorted = res ? [...res.findings].sort((a, b) => b.probability / b.threshold - a.probability / a.threshold) : [];
  const flagged = sorted.filter((f) => f.flagged);
  const k = exp && info ? info.classes.indexOf(exp.finding) : -1;

  return (
    <div className="page">
      <header><h1>Predict</h1><p>Upload an X-ray, add what you know about the patient, and see which of 14 findings the model suspects. You can leave either part out. For teaching only, not for real diagnosis.</p></header>
      <div className="predict">
        <form className="card" onSubmit={submit}>
          <ImagePicker file={file} onFile={(f) => { setFile(f); setTruth(null); }} />
          <label className="inline"><input type="checkbox" checked={useClinic} onChange={(e) => setUseClinic(e.target.checked)} />Use clinical data</label>
          <ClinicalFields value={clinical} onChange={setClinical} disabled={!useClinic} />
          <button disabled={busy || (!file && !useClinic)}>{busy ? "Reading the X-ray" : "Predict"}</button>
          {error && <p className="error" role="alert">{error}</p>}
          {examples.length > 0 && <><h3>Or try an X-ray from the test set</h3>
            <div className="examples">{examples.map((x) => (
              <button type="button" key={x.file} disabled={busy} onClick={() => tryExample(x)}><img src={`/examples/${x.file}`} alt="" />{x.labels.length ? x.labels.map(label).join(", ") : "Normal"}</button>
            ))}</div></>}
        </form>
        <section className="card result" aria-live="polite">
          {!res && <p className="empty">{busy ? "Working on it" : "The result appears here."}</p>}
          {res && <>
            <h2>{flagged.length ? flagged.slice(0, 3).map((f) => label(f.name)).join(", ") + (flagged.length > 3 ? ` and ${flagged.length - 3} more` : "") : "No finding"}</h2>
            <p>{flagged.length
              ? `Strongest suspicion: ${label(res.prediction)}, ${pct(res.confidence)} probability. Chance of any finding: ${pct(res.any_finding)}.`
              : `No probability is above its alert level. Chance that the X-ray is normal: ${pct(res.confidence)}.`}</p>
            {res.warnings.includes("out_of_domain") && <p className="warn">This image does not look like the X-rays the model learned from. Do not trust this result.</p>}
            {res.missing_modalities.includes("image") && <p className="warn">No image was given. Clinical data alone is a weak guide.</p>}
            {res.missing_modalities.includes("clinical") && <p className="note">No clinical data was given. The model relied on the image alone.</p>}
            {sent.truth && <p className="note">Label in the NIH test set: {sent.truth.length ? sent.truth.map(label).join(", ") : "No finding"}.</p>}
            <div className={sent.file ? "sides" : ""}>
              {sent.file && <Overlay file={sent.file} heatmap={exp?.heatmap} />}
              <div>
                <table className="probs"><thead><tr><th>Finding</th><th>Probability</th><th /></tr></thead>
                  <tbody>{sorted.map((f) => (
                    <tr key={f.name} className={f.flagged ? "flag" : ""}>
                      <td><button className={`link ${exp?.finding === f.name ? "on" : ""}`} onClick={() => explain(sent, f.name)}>{label(f.name)}</button></td>
                      <td><i className="bar"><b style={{ width: pct(f.probability) }} /><s style={{ left: pct(f.threshold) }} /></i></td>
                      <td>{pct(f.probability, f.probability < 0.1 ? 1 : 0)}</td></tr>
                  ))}</tbody></table>
                <p className="hint">The dark tick is the alert level of each finding. Click a finding to see its explanation.</p>
              </div>
            </div>
            {!exp && !error && <p className="hint">Preparing the explanation</p>}
            {exp && <div className="why">
              <h3>Why {label(exp.finding)}?</h3>
              {k >= 0 && info.sensitivity[k] != null && <p className="hint">On validation X-rays, this alert caught {pct(info.sensitivity[k])} of true cases and stayed silent on {pct(info.specificity[k])} of the others.</p>}
              <div className="sides"><div><h4>Image or clinical data</h4><Signed rows={[["Image", exp.modalities.image], ["Clinical", exp.modalities.clinical]]} /></div>
                {exp.clinical && <div><h4>Within the clinical data</h4><Signed rows={[["Age", exp.clinical.age], ["Sex", exp.clinical.sex], ["View", exp.clinical.view], ["Earlier X-rays", exp.clinical.followup]]} /></div>}</div>
              <p className="hint">Orange raises the probability, blue lowers it (Shapley values, log-odds).</p>
            </div>}
            {info && <Feedback key={res.request_id} id={res.request_id} classes={info.classes} />}
            <p className="hint">Model version {res.model_version.split(":")[1]}, {Math.round(res.latency_ms)} ms. The image is not stored.</p>
          </>}
        </section>
      </div>
    </div>
  );
}
