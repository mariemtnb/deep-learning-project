import React, { useCallback, useEffect, useRef, useState } from "react";

export async function api(path, options) {
  let res;
  try { res = await fetch(path, options); } catch { throw new Error("The server is not answering. Is start.bat still running?"); }
  const body = await res.json().catch(() => ({}));
  if (!res.ok) {
    const d = body.detail;
    throw new Error(Array.isArray(d) ? d.map((e) => `${e.loc?.at(-1)}: ${e.msg}`).join("; ") : d || `Request failed (${res.status})`);
  }
  return body;
}
export const sendJson = (path, data, method = "POST") =>
  api(path, { method, headers: { "Content-Type": "application/json" }, body: JSON.stringify(data) });

export const label = (c) => c.replace("_", " ").replace("Thickening", "thickening");
export const pct = (v, d = 0) => `${(100 * v).toFixed(d)}%`;
export const when = (t) => new Date(t * 1000).toLocaleString([], { dateStyle: "medium", timeStyle: "short" });

/* Loads path now, then every `every` ms while it is a number. */
export function useApi(path, every) {
  const [data, setData] = useState(null);
  const [error, setError] = useState("");
  const reload = useCallback(() => api(path).then((d) => { setData(d); setError(""); return d; }).catch((e) => setError(e.message)), [path]);
  useEffect(() => { reload(); }, [reload]);
  useEffect(() => {
    if (!every) return;
    const t = setInterval(reload, every);
    return () => clearInterval(t);
  }, [reload, every]);
  return { data, error, reload };
}

export function ImagePicker({ file, onFile }) {
  const [url, setUrl] = useState("");
  const [over, setOver] = useState(false);
  const input = useRef();
  useEffect(() => {
    if (!file) { setUrl(""); return; }
    const u = URL.createObjectURL(file);
    setUrl(u);
    return () => URL.revokeObjectURL(u);
  }, [file]);
  return (
    <div className={`drop ${over ? "over" : ""}`} onDragOver={(e) => { e.preventDefault(); setOver(true); }} onDragLeave={() => setOver(false)}
      onDrop={(e) => { e.preventDefault(); setOver(false); if (e.dataTransfer.files[0]) onFile(e.dataTransfer.files[0]); }}>
      {url ? <img src={url} alt="Selected X-ray" /> : <p>Drop a frontal chest X-ray here<br />PNG or JPEG, up to 25 MB</p>}
      <div className="actions">
        <button type="button" className="ghost" onClick={() => input.current.click()}>{file ? "Change image" : "Choose image"}</button>
        {file && <button type="button" className="ghost" onClick={() => onFile(null)}>Remove</button>}
      </div>
      <input ref={input} type="file" accept="image/png,image/jpeg" aria-label="X-ray image"
        onChange={(e) => { if (e.target.files[0]) onFile(e.target.files[0]); e.target.value = ""; }} />
    </div>
  );
}

export function ClinicalFields({ value, onChange, disabled }) {
  const set = (k) => (e) => onChange({ ...value, [k]: e.target.value });
  return (
    <fieldset className="clinical" disabled={disabled}>
      <label>Age<input type="number" min="0" max="120" value={value.age} onChange={set("age")} /></label>
      <label>Sex<select value={value.sex} onChange={set("sex")}><option value="">Choose</option><option value="F">Female</option><option value="M">Male</option></select></label>
      <label>View<select value={value.view} onChange={set("view")}><option value="">Choose</option><option value="PA">PA (standing)</option><option value="AP">AP (often in bed)</option></select></label>
      <label>Earlier X-rays<input type="number" min="0" max="500" value={value.followup} onChange={set("followup")} /></label>
    </fieldset>
  );
}
export const emptyClinical = { age: "", sex: "", view: "", followup: "0" };

export function FindingChecks({ classes, value, onChange }) {
  return (
    <div className="checks">{classes.map((c) => (
      <label key={c}><input type="checkbox" checked={value.includes(c)}
        onChange={(e) => onChange(e.target.checked ? [...value, c] : value.filter((x) => x !== c))} />{label(c)}</label>
    ))}</div>
  );
}
