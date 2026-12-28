"""Page « Final evaluation » du site (Tâche 5) : outputs/evaluation.html, depuis reports/t5."""
from __future__ import annotations

import argparse
import json
import math

from src.common.config import Config, load_config
from src.common.tracking import stage_run
from src.reporting.results_page import CSS, FILL, INK, LINE, MUT, esc, svg_open

NAME = {"image_only": "Image only", "tabular_only": "Clinical only", "late": "Late fusion",
        "concat": "Concatenation", "film_gate": "FiLM + gate"}
COL = {"image_only": "#5b6b7a", "tabular_only": "#b08a2e", "late": "#6b8f3a",
       "concat": "#2f88a6", "film_gate": "#c8622a"}
ABL = {"Modèle complet": "Full model (FiLM + gate)",
       "Sans clinique (image seule)": "No clinical data",
       "Sans image (clinique seule)": "No image",
       "Fusion → concaténation": "Concatenation instead of FiLM",
       "Fusion → fusion tardive": "Late fusion instead of FiLM",
       "Sans « modality dropout »": "No modality dropout",
       "Sans perte auxiliaire": "No auxiliary loss",
       "Encodeur affiné → figé (ImageNet)": "Frozen ImageNet encoder",
       "Sans augmentation": "No augmentation", "Sans pondération des classes": "No class weights"}
CORR = {"flou": "Blur (radius)", "bruit": "Noise (std)", "occlusion": "Hidden area (share)",
        "assombrissement": "Brightness (factor)", "jpeg": "JPEG quality"}


def num(v, d=3) -> str:
    return "n/a" if v is None or (isinstance(v, float) and math.isnan(v)) else f"{v:.{d}f}"


def signed(v, d=3) -> str:
    return "n/a" if v is None else f"{v:+.{d}f}".replace("-", "−")


def table(head, rows) -> str:
    h = "".join(f"<th{' class=num' if i else ''}>{esc(x)}</th>" for i, x in enumerate(head))
    b = "".join("<tr>" + "".join(f"<td class={'num' if i else 'k'}>{x}</td>"
                                 for i, x in enumerate(r)) + "</tr>" for r in rows)
    return f"<div class=scroll><table><thead><tr>{h}</tr></thead><tbody>{b}</tbody></table></div>"


def forest(rows) -> str:
    """rows : (nom, différence, (bas, haut))."""
    w, lab, row = 680, 235, 30
    m = max(max(abs(a), abs(b)) for _, _, (a, b) in rows) * 1.1 or .01
    x = lambda v: lab + (w - lab - 90) * (v + m) / (2 * m)  # noqa: E731
    h = row * len(rows) + 30
    o = [svg_open(w, h), f'<line x1="{x(0)}" x2="{x(0)}" y1="4" y2="{h-24}" stroke="{MUT}"/>']
    for i, (n, d, (a, b)) in enumerate(rows):
        y, real = 18 + i * row, a > 0 or b < 0
        c = (FILL if d > 0 else "#c8622a") if real else "#a9b4bd"
        o.append(f'<text x="0" y="{y+4}" font-size="13" fill="{INK}">{esc(n)}</text>'
                 f'<line x1="{x(a):.1f}" x2="{x(b):.1f}" y1="{y}" y2="{y}" stroke="{c}" '
                 f'stroke-width="3"/><circle cx="{x(d):.1f}" cy="{y}" r="5" fill="{c}"/>'
                 f'<text x="{w}" y="{y+4}" font-size="12" text-anchor="end" fill="{INK}">'
                 f'{signed(d, 4)}</text>')
    o.append(f'<text x="{x(0)}" y="{h-6}" text-anchor="middle" font-size="11" fill="{MUT}">'
             "no difference</text></svg>")
    return "".join(o)


def lines(title, xs, series, xfmt=str) -> str:
    """series : {famille: [auc]}"""
    w, h, L, R, T, B = 340, 210, 38, 10, 26, 28
    v = [q for s in series.values() for q in s]
    lo, hi = math.floor(min(v) * 20) / 20, math.ceil(max(v) * 20) / 20
    hi = max(hi, lo + .05)
    X = lambda i: L + (w - L - R) * i / max(len(xs) - 1, 1)  # noqa: E731
    Y = lambda q: T + (h - T - B) * (hi - q) / (hi - lo)  # noqa: E731
    o = [svg_open(w, h), f'<text x="0" y="13" font-size="13" font-weight="600" fill="{INK}">'
                         f'{esc(title)}</text>']
    for q in (lo, (lo + hi) / 2, hi):
        o.append(f'<line x1="{L}" x2="{w-R}" y1="{Y(q):.1f}" y2="{Y(q):.1f}" stroke="{LINE}"/>'
                 f'<text x="{L-5}" y="{Y(q)+4:.1f}" text-anchor="end" font-size="11" fill="{MUT}">'
                 f'{q:.2f}</text>')
    for i, q in enumerate(xs):
        o.append(f'<text x="{X(i):.1f}" y="{h-10}" text-anchor="middle" font-size="11" '
                 f'fill="{MUT}">{esc(xfmt(q))}</text>')
    for f, s in series.items():
        pts = " ".join(f"{X(i):.1f},{Y(q):.1f}" for i, q in enumerate(s))
        o.append(f'<polyline points="{pts}" fill="none" stroke="{COL[f]}" stroke-width="2"/>')
        o += [f'<circle cx="{X(i):.1f}" cy="{Y(q):.1f}" r="3" fill="{COL[f]}">'
              f"<title>{NAME[f]}: {q:.3f}</title></circle>" for i, q in enumerate(s)]
    return "<div>" + "".join(o) + "</svg></div>"


def legend(fams) -> str:
    return "<p class=legend>" + "".join(
        f'<span><i style="background:{COL[f]}"></i>{NAME[f]}</span>' for f in fams) + "</p>"


def section(n, title, note, body) -> str:
    return (f'<section><div class="snum">{n:02d}</div><h2>{esc(title)}</h2>'
            f'<p class="note">{note}</p>{body}</section>')


def build(r: dict) -> str:
    P, S = r["protocol"], r["selection"]
    fam, seeds = P["families"], len(P["seeds"])
    order = sorted(fam, key=lambda f: -fam[f]["auc_mean"])
    chosen = S["family"]
    pct = lambda v: f"{100 * float(v):.0f}%"  # noqa: E731

    perf = table(["Model", "AUC, mean ± std", "95% interval", "Average precision",
                  "Calibration error"],
                 [[NAME[f] + (" (in use)" if f == chosen else ""),
                   f"{fam[f]['auc_mean']:.3f} ± {fam[f]['auc_std']:.3f}",
                   f"{fam[f]['ci95'][0]:.3f} to {fam[f]['ci95'][1]:.3f}",
                   num(fam[f]["ap_mean"]), num(fam[f]["ece_calibrated"])] for f in order])
    diff = forest([(f"{NAME[a]} vs {NAME[b]}", t["diff"], t["ci95"])
                   for k, t in P["tests"].items() for a, b in [k.split("_vs_")]])
    cl = list(fam[chosen]["auc_per_class"])
    cl.sort(key=lambda c: -(fam[chosen]["auc_per_class"][c] or 0))
    per = table(["Finding", *[NAME[f] for f in order]],
                [[esc(c.replace("_", " ")), *[num(fam[f]["auc_per_class"][c]) for f in order]]
                 for c in cl])
    ab = r["ablation"]["rows"]
    abl = forest([(ABL.get(q["name"], q["name"]), q["diff_ensemble"], q["ci95"]) for q in ab[1:]])
    R = r["robustness"]
    miss = "".join(lines(t, list(next(iter(R["missing"][k].values()))),
                         {f: [q["mean"] for q in v.values()] for f, v in R["missing"][k].items()},
                         pct)
                   for k, t in (("image", "Share of missing images"),
                                ("tabular", "Share of missing clinical data")))
    corr = "".join(lines(CORR.get(k, k), list(next(iter(d.values()))),
                         {f: list(v.values()) for f, v in d.items()}) for k, d in R["image"].items())
    E = r["explain"]
    mod = table(["Model", "From the image", "From clinical data", "Interaction share"],
                [[NAME[f], signed(E["modality"][f]["phi_image"]),
                  signed(E["modality"][f]["phi_clinic"]),
                  f"{100 * E['emap'][f]['interaction_share']:.1f}%"] for f in E["modality"]])
    L = E["localisation"]
    loc = table(["Heatmap method", "Boxes hit"],
                [[k, f"{L[k]:.0f}%"] for k in ("Grad-CAM", "Integrated Gradients", "Occlusion")]
                + [["Random point", f"{L['hasard']:.0f}%"]])
    lat, qz = S["latency"], S["quantization"]
    dep = table(["", "Value"], [
        ["Chosen model", f"{NAME[chosen]}, seed {S['seed']}"],
        ["Test AUC of this model", num(S["metrics"]["auc"])],
        ["Time per X-ray, CPU", f"{lat['onnx_cpu']['p50_ms']:.0f} ms (p95 "
                                f"{lat['onnx_cpu']['p95_ms']:.0f} ms)"],
        *([["Time per X-ray, GPU", f"{lat['torch_gpu']['p50_ms']:.0f} ms (p95 "
                                   f"{lat['torch_gpu']['p95_ms']:.0f} ms)"]]
          if "torch_gpu" in lat else []),               # évalué sur une machine sans GPU
        ["Size", f"{S['size_mb']['encoder_fp32'] + S['size_mb']['head']:.0f} MB"],
        ["8-bit version (not used)", f"{qz['size_mb']:.0f} MB, AUC {qz['auc_int8']:.3f} against "
                                     f"{qz['auc_fp32']:.3f} on the same {qz['n']:,} X-rays"]])
    fus = [f for f in order if f != "tabular_only"]
    css = CSS + f"""
  .plots{{display:grid;grid-template-columns:repeat(auto-fit,minmax(290px,1fr));gap:18px}}
  .legend span{{margin-right:16px;font-size:13px;white-space:nowrap}}
  .legend i{{display:inline-block;width:11px;height:11px;margin-right:5px}}
  .scroll{{overflow-x:auto}} section svg{{max-width:760px;height:auto;color:{INK}}}
"""
    return f"""<!doctype html><html lang="en"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>Final evaluation</title><style>{css}</style></head><body>
<header><h1>Final evaluation</h1>
<p class="lede">The five models again, now with an image encoder fine-tuned on X-rays, tuned
hyperparameters and {seeds} seeds. All scores come from the official NIH test set:
{P['n_test']:,} X-rays of {P['n_patients']:,} patients never seen in training.</p></header><main>
{section(1, "Accuracy", "Macro AUC over 14 findings: 0.5 is chance, 1 is perfect. The mean is "
  "over seeds; the interval is a bootstrap over patients, for the average of the seeds.", perf)}
{section(2, "Are the differences real?", "Difference in AUC with its 95% interval. Grey means "
  "the interval contains zero, so the difference may be chance.",
  f'<div class="chart">{diff}</div>')}
{section(3, "Accuracy per finding", "Test AUC, mean over seeds.", per)}
{section(4, "What each part is worth", "Change in AUC when one part of the FiLM + gate model is "
  "removed or replaced. Left of the line: the part was useful.", f'<div class="chart">{abl}</div>')}
{section(5, "Missing data", "Test AUC when part of the X-rays or clinical records are hidden.",
         legend([*fus, 'tabular_only']) + f'<div class="plots">{miss}</div>')}
{section(6, "Degraded images", "Test AUC as the image gets worse, from left to right.",
         legend(fus) + f'<div class="plots">{corr}</div>')}
{section(7, "What the prediction uses", "Contribution of each input to the AUC (exact Shapley "
  "values) and share of the prediction that needs both inputs together (EMAP).", mod)}
{section(8, "Do the heatmaps point at the disease?", f"Share of the {L['n_boxes']} boxes drawn by "
  "radiologists that contain the hottest point.", loc)}
{section(9, "Model in use", "Chosen on validation data only, with rules fixed in advance.", dep)}
</main><footer>Built by <code>src/reporting/evaluation_page.py</code> from
<code>reports/t5/*.json</code>.</footer></body></html>"""


def run(cfg: Config) -> None:
    with stage_run("evaluation_page", cfg) as rec:
        names = ("protocol", "ablation", "robustness", "explain", "selection")
        r = {n: json.loads(cfg.report(f"t5/{n}.json").read_text(encoding="utf-8")) for n in names}
        out = cfg.path("outputs") / "evaluation.html"
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(build(r), encoding="utf-8")
        rec.outputs(out)


def main(argv=None) -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="configs/params.yaml")
    run(load_config(ap.parse_args(argv).config))


if __name__ == "__main__":
    main()
