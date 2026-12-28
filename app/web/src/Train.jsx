import React, { useEffect, useRef, useState } from "react";
import { api, ClinicalFields, emptyClinical, FindingChecks, ImagePicker, label, pct, sendJson, useApi, when } from "./lib.jsx";

const LOG = 4;
const signed = (v) => `${v >= 0 ? "+" : "−"}${Math.abs(v).toFixed(LOG)}`;

function AddXray({ classes, onAdded }) {
  const [file, setFile] = useState(null);
  const [clinical, setClinical] = useState(emptyClinical);
  const [description, setDescription] = useState("");
  const [labels, setLabels] = useState([]);
  const [normal, setNormal] = useState(false);
  const [msg, setMsg] = useState("");
  const [error, setError] = useState("");
  const [busy, setBusy] = useState(false);

  const suggest = async () => {
    try {
      const r = await sendJson("/api/xrays/suggest-labels", { text: description });
      setLabels([...new Set([...labels, ...r.labels])]);
      if (r.labels.length) setNormal(false);
      setMsg(r.labels.length ? `Ticked from the description: ${r.labels.map(label).join(", ")}. Check them before saving.` : "No finding was recognised in the description.");
    } catch (e) { setError(e.message); }
  };
  const save = async (force) => {
    setBusy(true); setError(""); setMsg("");
    const f = new FormData();
    if (file) f.append("image", file);
    Object.entries(clinical).forEach(([k, v]) => v !== "" && f.append(k, v));
    f.append("description", description);
    f.append("labels", labels.join(","));
    f.append("normal", normal);
    if (force) f.append("force", true);
    try {
      if (!file) throw new Error("Choose an X-ray image first");
      await api("/api/xrays", { method: "POST", body: f });
      setFile(null); setClinical(emptyClinical); setDescription(""); setLabels([]); setNormal(false);
      setMsg("Added. Retrain the model below to use it.");
      onAdded();
    } catch (e) {
      if (e.message.startsWith("NOT_XRAY") && window.confirm("This image does not look like the chest X-rays the model learned from. Add it anyway?")) { setBusy(false); return save(true); }
      setError(e.message.replace("NOT_XRAY: ", ""));
    }
    setBusy(false);
  };
  return (
    <section className="card"><h2>Add an X-ray</h2>
      <div className="addx">
        <ImagePicker file={file} onFile={setFile} />
        <div>
          <ClinicalFields value={clinical} onChange={setClinical} />
          <label className="block">Description
            <textarea rows="3" maxLength="4000" value={description} placeholder="For example: large right pleural effusion, no pneumothorax" onChange={(e) => setDescription(e.target.value)} /></label>
          <button type="button" className="ghost" disabled={!description.trim()} onClick={suggest}>Tick findings from the description</button>
          <h3>Findings</h3>
          <FindingChecks classes={classes} value={labels} onChange={(v) => { setLabels(v); if (v.length) setNormal(false); }} />
          <label className="inline"><input type="checkbox" checked={normal} onChange={(e) => { setNormal(e.target.checked); if (e.target.checked) setLabels([]); }} />Normal X-ray, no finding</label>
          <p className="hint">The model learns from the image, the clinical data and the ticked findings. The description is kept for people to read.</p>
          <button disabled={busy} onClick={() => save(false)}>{busy ? "Saving" : "Add to training data"}</button>
          {msg && <p className="ok" role="status">{msg}</p>}{error && <p className="error" role="alert">{error}</p>}
        </div>
      </div>
    </section>
  );
}

function XrayRow({ x, classes, onChanged }) {
  const [edit, setEdit] = useState(null);
  const [error, setError] = useState("");
  const act = async (job) => { try { await job(); setEdit(null); setError(""); onChanged(); } catch (e) { setError(e.message); } };
  return (
    <li>
      <img src={`/api/xrays/${x.id}/image`} alt="" loading="lazy" />
      <div>
        <b>{x.labels.length ? x.labels.map(label).join(", ") : "Normal"}</b>
        <p className="hint">{x.age} years, {x.sex === "F" ? "female" : "male"}, {x.view}. Added {when(x.created)}. {x.used_in ? `First used in version ${x.used_in}.` : "Not used for training yet."}</p>
        {edit ? <>
          <textarea aria-label="Description" rows="3" maxLength="4000" value={edit.description} onChange={(e) => setEdit({ ...edit, description: e.target.value })} />
          <FindingChecks classes={classes} value={edit.labels} onChange={(labels) => setEdit({ ...edit, labels })} />
          <div className="actions"><button onClick={() => act(() => sendJson(`/api/xrays/${x.id}`, edit, "PATCH"))}>Save</button><button className="ghost" onClick={() => setEdit(null)}>Cancel</button></div>
        </> : <p>{x.description || "No description."}</p>}
        {error && <p className="error">{error}</p>}
      </div>
      {!edit && <div className="actions">
        <button className="ghost" onClick={() => setEdit({ description: x.description, labels: x.labels })}>Edit</button>
        <button className="ghost danger" onClick={() => window.confirm("Delete this X-ray?") && act(() => api(`/api/xrays/${x.id}`, { method: "DELETE" }))}>Delete</button>
      </div>}
    </li>
  );
}

function Result({ r }) {
  return (
    <div className="outcome">
      <p><b>{r.promoted ? `Version ${r.challenger} is now in use.` : r.passed ? `Version ${r.challenger} passed every check. Use it from the list below.` : `Version ${r.challenger} failed a check, so version ${r.champion} stays in use.`}</b></p>
      <table><thead><tr><th>Check on the NIH test set</th><th>Result</th><th>Limit</th><th /></tr></thead><tbody>
        {r.rules.map((q) => <tr key={q.rule}><td>{q.rule.replace("_", " ")}</td><td>{q.rule.startsWith("Cal") ? q.value.toFixed(LOG) : signed(q.value)}</td><td>{q.rule.startsWith("Cal") ? `at most ${q.limit.toFixed(LOG)}` : `at least ${signed(q.limit)}`}</td><td className={q.ok ? "ok" : "error"}>{q.ok ? "Passed" : "Failed"}</td></tr>)}
      </tbody></table>
      <p>AUC {r.champion_auc.toFixed(LOG)} before, {r.challenger_auc.toFixed(LOG)} after. 95% interval of the change: {signed(r.diff_ci95[0])} to {signed(r.diff_ci95[1])}{r.diff_ci95[0] <= 0 && r.diff_ci95[1] >= 0 ? ", so it may be chance" : ""}.</p>
      {r.effect_on_new.some((x) => x.labels.length) && <><h3>Your X-rays, before and after</h3>
        <ul className="plain">{r.effect_on_new.flatMap((x) => x.labels.map((l) => <li key={x.id + l.name}>{x.filename}: {label(l.name)} {pct(l.before, 1)} to {pct(l.after, 1)}</li>))}</ul></>}
    </div>
  );
}

export default function Train({ info, onModel }) {
  const xrays = useApi("/api/xrays");
  const models = useApi("/api/models");
  const [poll, setPoll] = useState(3000);
  const jobs = useApi("/api/jobs", poll);
  const [weight, setWeight] = useState(1);
  const [auto, setAuto] = useState(false);
  const [error, setError] = useState("");
  const list = (jobs.data || []).filter((j) => j.kind === "retrain");
  const active = (jobs.data || []).find((j) => ["queued", "running"].includes(j.status));
  const was = useRef(null);
  useEffect(() => { setPoll(active ? 1000 : 5000); }, [!!active]);
  useEffect(() => {
    if (was.current && !active) { models.reload(); xrays.reload(); onModel(); }
    was.current = active?.id;
  }, [active?.id]);
  const classes = info?.classes || [];
  const n = xrays.data?.length ?? 0;
  const act = async (job) => { setError(""); try { await job(); jobs.reload(); models.reload(); onModel(); } catch (e) { setError(e.message); } };

  return (
    <div className="page">
      <header><h1>Training X-rays</h1><p>Add labelled X-rays, retrain the model on them, and compare the new version with the current one before using it.</p></header>
      <AddXray classes={classes} onAdded={xrays.reload} />
      <section className="card"><h2>Added X-rays ({n})</h2>
        {xrays.error && <p className="error">{xrays.error}</p>}
        {n ? <ul className="xrays">{xrays.data.map((x) => <XrayRow key={x.id} x={x} classes={classes} onChanged={xrays.reload} />)}</ul> : <p className="hint">None yet. X-rays you add above are listed here.</p>}
      </section>
      <section className="card"><h2>Retrain</h2>
        <p>Trains the fusion network again on the {(info?.n_train ? info.n_train - info.n_added : 77724).toLocaleString()} project X-rays plus the {n} you added. The image encoder stays as it is.</p>
        <label className="block">Weight of each added X-ray: {weight}
          <input type="range" min="1" max="100" value={weight} onChange={(e) => setWeight(+e.target.value)} /></label>
        <p className="hint">At 1, a new X-ray counts as much as any other, so a few change almost nothing. A higher weight makes them count more, but can hurt accuracy elsewhere.</p>
        <label className="inline"><input type="checkbox" checked={auto} onChange={(e) => setAuto(e.target.checked)} />Use the new version automatically if it passes every check</label>
        <button disabled={!!active} onClick={() => act(() => sendJson("/api/retrain", { auto_promote: auto, weight }))}>Retrain the model</button>
        {active && <div className="progress" role="status"><progress value={active.progress} max="1" /><span>{active.kind === "drift" ? "Drift simulation is running" : active.message}</span></div>}
        {error && <p className="error" role="alert">{error}</p>}
        {list[0]?.status === "failed" && <p className="error">The last retraining failed: {list[0].message}</p>}
        {list[0]?.status === "done" && <><h3>Last retraining, {when(list[0].finished)}, {list[0].result.n_added} added X-rays</h3><Result r={list[0].result} /></>}
      </section>
      <section className="card"><h2>Model versions</h2>
        {models.error && <p className="error">{models.error}</p>}
        <div className="scroll free"><table><thead><tr><th>Version</th><th>Created</th><th>Origin</th><th>Added X-rays</th><th>Test AUC</th><th>Calibration error</th><th /></tr></thead>
          <tbody>{(models.data || []).map((m) => (
            <tr key={m.version}><td>{m.version}</td><td>{when(m.created)}</td><td>{{ tache5: "Task 5 selection", bundle: "Task 5 selection", retraining: "Retraining" }[m.tags.origin] || m.tags.origin}</td><td>{m.tags.n_added || 0}</td>
              <td>{m.metrics.reference_auc?.toFixed(LOG)}</td><td>{m.metrics.reference_ece?.toFixed(LOG)}</td>
              <td>{m.alias === "champion" ? <b className="ok">In use</b> : <button className="ghost" disabled={!!active} onClick={() => (m.tags.criteria_passed !== "False" || window.confirm("This version failed a check. Use it anyway?")) && act(() => api(`/api/models/${m.version}/promote`, { method: "POST" }))}>Use this version</button>}</td></tr>
          ))}</tbody></table></div>
      </section>
    </div>
  );
}
