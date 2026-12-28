"""Étape `results_page` : page « Model results » de l'interface (Tâche 4).

Entrées : reports/eval/<exp>.json, reports/metrics.json, reports/comparison.json,
          reports/plots/<exp>/learning_curves.png
Sortie  : outputs/results.html  (servie par app/server.py sur /results)

Page statique autonome, comme outputs/dashboard.html : graphiques en SVG inline,
courbes d'apprentissage intégrées en base64, aucun JavaScript ni CDN.
"""
from __future__ import annotations

import argparse
import base64
import html
import json

from src.common.config import Config, load_config
from src.common.tracking import stage_run

ORDER = ["image_only", "tabular_only", "late", "concat", "film_gate"]
NAME = {"image_only": "Image only", "tabular_only": "Clinical only",
        "late": "Late fusion (mean)", "concat": "Concatenation",
        "film_gate": "FiLM + gate (Task 3 choice)"}
SHORT = {"image_only": "image", "tabular_only": "clinical", "late": "late",
         "concat": "concat", "film_gate": "FiLM+gate"}
ROLE = {"image_only": "baseline", "tabular_only": "baseline", "late": "simple fusion",
        "concat": "simple fusion", "film_gate": "retained fusion"}

INK, MUT, FAINT, LINE = "#15202b", "#5b6b7a", "#8a97a3", "#e6eaef"
FILL, NEU, ACC, NEG = "#2f88a6", "#c7d0d8", "#1f6f8b", "#b4553a"


def esc(x) -> str:
    return html.escape(str(x))


def svg_open(w: int, h: int) -> str:
    return (f'<svg viewBox="0 0 {w} {h}" width="100%" height="{h}" '
            f'font-family="ui-sans-serif,system-ui,sans-serif" role="img" '
            f'preserveAspectRatio="xMinYMin meet">')


def auc_chart(ev: dict, exps: list[str]) -> str:
    """Point ± écart-type sur 3 graines. Axe tronqué (0.60 à 0.76), indiqué sur le graphe."""
    w, label_w, right = 680, 200, 70
    lo, hi = 0.60, 0.76
    row, top = 34, 10
    h = top + row * len(exps) + 30
    px = lambda v: label_w + (w - label_w - right) * (v - lo) / (hi - lo)  # noqa: E731
    out = [svg_open(w, h)]
    for t in [0.60, 0.64, 0.68, 0.72, 0.76]:
        x = px(t)
        out.append(f'<line x1="{x:.1f}" y1="{top-4}" x2="{x:.1f}" y2="{h-26}" stroke="{LINE}"/>')
        out.append(f'<text x="{x:.1f}" y="{h-10}" text-anchor="middle" font-size="11" '
                   f'fill="{FAINT}">{t:.2f}</text>')
    best = max(exps, key=lambda e: ev[e]["test_auc"]["mean"])
    for i, e in enumerate(exps):
        m, s = ev[e]["test_auc"]["mean"], ev[e]["test_auc"]["std"]
        y = top + i * row + row / 2
        col = ACC if e == best else (NEU if e == "tabular_only" else FILL)
        out.append(f'<text x="{label_w-10}" y="{y+4}" text-anchor="end" font-size="12.5" '
                   f'fill="{INK}">{esc(NAME[e])}</text>')
        out.append(f'<line x1="{px(lo):.1f}" y1="{y}" x2="{px(m):.1f}" y2="{y}" '
                   f'stroke="{col}" stroke-width="2" opacity=".35"/>')
        out.append(f'<line x1="{px(m-s):.1f}" y1="{y}" x2="{px(m+s):.1f}" y2="{y}" '
                   f'stroke="{INK}" stroke-width="1.5"/>')
        out.append(f'<circle cx="{px(m):.1f}" cy="{y}" r="5.5" fill="{col}"/>')
        out.append(f'<text x="{px(m+s)+8:.1f}" y="{y+4}" font-size="12" fill="{MUT}" '
                   f'font-variant-numeric="tabular-nums">{m:.4f} ± {s:.4f}</text>')
    out.append("</svg>")
    return "".join(out)


def forest(comp: dict) -> str:
    """Écarts d'AUC avec IC 95 % bootstrap par patient."""
    w, label_w, right = 680, 200, 150
    lo, hi = -0.008, 0.008
    row, top = 32, 8
    keys = list(comp)
    h = top + row * len(keys) + 30
    px = lambda v: label_w + (w - label_w - right) * (v - lo) / (hi - lo)  # noqa: E731
    out = [svg_open(w, h)]
    for t in [-0.008, -0.004, 0.0, 0.004, 0.008]:
        x = px(t)
        out.append(f'<line x1="{x:.1f}" y1="{top-4}" x2="{x:.1f}" y2="{h-26}" '
                   f'stroke="{INK if t == 0 else LINE}" stroke-width="{1.2 if t == 0 else 1}"/>')
        out.append(f'<text x="{x:.1f}" y="{h-10}" text-anchor="middle" font-size="11" '
                   f'fill="{FAINT}">{t:+.3f}</text>')
    for i, k in enumerate(keys):
        d, (a, b) = comp[k]["diff"], comp[k]["ci95"]
        y = top + i * row + row / 2
        sig = a > 0 or b < 0
        col = (ACC if d > 0 else NEG) if sig else FAINT
        lhs, rhs = k.split("_vs_")
        out.append(f'<text x="{label_w-10}" y="{y+4}" text-anchor="end" font-size="12.5" '
                   f'fill="{INK}">{esc(SHORT.get(lhs, lhs))} vs {esc(SHORT.get(rhs, rhs))}</text>')
        out.append(f'<line x1="{px(a):.1f}" y1="{y}" x2="{px(b):.1f}" y2="{y}" '
                   f'stroke="{col}" stroke-width="2.5"/>')
        out.append(f'<circle cx="{px(d):.1f}" cy="{y}" r="5" fill="{col}"/>')
        verdict = "significant" if sig else "not significant"
        out.append(f'<text x="{w-right+12}" y="{y+4}" font-size="11.5" fill="{col}">'
                   f'{d:+.4f} · {verdict}</text>')
    out.append("</svg>")
    return "".join(out)


def heat_cell(v: float, lo: float, hi: float) -> str:
    t = max(0.0, min(1.0, (v - lo) / (hi - lo)))
    # blanc -> bleu accent
    r, g, b = (round(255 + (c - 255) * t) for c in (47, 136, 166))
    fg = "#fff" if t > 0.6 else INK
    return f'<td class="num" style="background:rgb({r},{g},{b});color:{fg}">{v:.3f}</td>'


def per_class_table(ev: dict, exps: list[str]) -> str:
    classes = list(ev[exps[0]]["auc_per_class"])
    vals = [ev[e]["auc_per_class"][c] for e in exps for c in classes]
    lo, hi = min(vals), max(vals)
    head = "".join(f"<th class='num'>{esc(SHORT[e])}</th>" for e in exps)
    rows = []
    for c in sorted(classes, key=lambda c: -ev[exps[0]]["auc_per_class"][c]):
        cells = "".join(heat_cell(ev[e]["auc_per_class"][c], lo, hi) for e in exps)
        rows.append(f"<tr><td class='k'>{esc(c.replace('_', ' '))}</td>{cells}</tr>")
    return f"<table class='heat'><tr><th>Finding</th>{head}</tr>{''.join(rows)}</table>"


def missing_table(ev: dict) -> str:
    rows = []
    for e in ["late", "concat", "film_gate"]:
        if e not in ev:
            continue
        full = ev[e]["test_auc"]["mean"]
        no_img = ev[e]["test_auc_without_image"]["mean"]
        no_tab = ev[e]["test_auc_without_tabular"]["mean"]

        def bar(v):
            pct = max(0, (v - 0.5) / (0.76 - 0.5)) * 100
            return (f"<td class='num'><span class='mini'><i style='width:{pct:.0f}%'></i></span>"
                    f"{v:.4f}</td>")
        rows.append(f"<tr><td class='k'>{esc(NAME[e])}</td>{bar(full)}{bar(no_tab)}{bar(no_img)}</tr>")
    return ("<table><tr><th>Model</th><th class='num'>Both modalities</th>"
            "<th class='num'>Clinical removed</th><th class='num'>Image removed</th></tr>"
            + "".join(rows) + "</table>")


def cost_table(ev: dict, exps: list[str]) -> str:
    rows = []
    for e in exps:
        d = ev[e]
        rows.append(
            f"<tr><td class='k'>{esc(NAME[e])}</td><td>{esc(ROLE[e])}</td>"
            f"<td class='num'>{d['params_trainable']:,}</td>"
            f"<td class='num'>{d['epoch_time_s']['mean']:.2f} s</td>"
            f"<td class='num'>{d['best_val_auc']['mean']:.4f}</td>"
            f"<td class='num'>{d['test_auc']['mean']:.4f}</td></tr>")
    return ("<table><tr><th>Model</th><th>Role</th><th class='num'>Trainable params</th>"
            "<th class='num'>Time / epoch</th><th class='num'>Val AUC</th>"
            "<th class='num'>Test AUC</th></tr>" + "".join(rows) + "</table>")


def curves(cfg: Config, exps: list[str]) -> str:
    figs = []
    for e in exps:
        p = cfg.report(f"plots/{e}/learning_curves.png")
        if not p.exists():
            continue
        b64 = base64.b64encode(p.read_bytes()).decode()
        figs.append(f"<figure class='shot'><img alt='Learning curves, {esc(NAME[e])}' "
                    f"src='data:image/png;base64,{b64}'><figcaption>{esc(NAME[e])}"
                    f"</figcaption></figure>")
    return f"<div class='gallery'>{''.join(figs)}</div>" if figs else ""


CSS = f"""
  *{{box-sizing:border-box}}
  body{{margin:0;background:#fff;color:{INK};font:15.5px/1.6 Georgia,ui-serif,serif}}
  header,main,footer{{max-width:980px;margin:0 auto;padding-left:24px;padding-right:24px}}
  header{{padding-top:48px;padding-bottom:8px}}
  .eyebrow{{font-family:ui-sans-serif,system-ui,sans-serif;font-size:12px;letter-spacing:.14em;
    text-transform:uppercase;color:{ACC};margin:0 0 10px}}
  h1{{font-size:32px;line-height:1.12;margin:0 0 12px;font-weight:600}}
  .lede{{color:{MUT};max-width:66ch;margin:0}}
  hr{{border:0;border-top:1px solid {LINE};margin:34px 0}}
  section{{margin:40px 0}}
  .snum{{font-family:ui-sans-serif,system-ui,sans-serif;font-size:12px;letter-spacing:.1em;color:{FAINT}}}
  h2{{font-family:ui-sans-serif,system-ui,sans-serif;font-size:19px;margin:2px 0 6px;font-weight:700}}
  .note{{color:{MUT};font-size:14.5px;margin:0 0 14px;max-width:72ch}}
  ul.obj{{margin:0;padding-left:20px}} ul.obj li{{margin:6px 0;max-width:74ch}}
  .facts{{display:grid;grid-template-columns:repeat(5,1fr);border:1px solid {LINE};
    border-radius:4px;overflow:hidden;margin:24px 0 6px}}
  .fact{{padding:14px;border-right:1px solid {LINE}}} .fact:last-child{{border-right:0}}
  .fact .n{{font-size:22px;font-weight:600;font-variant-numeric:tabular-nums}}
  .fact .k{{font-family:ui-sans-serif,system-ui,sans-serif;font-size:10.5px;letter-spacing:.05em;
    text-transform:uppercase;color:{FAINT};margin-top:3px}}
  @media(max-width:760px){{.facts{{grid-template-columns:repeat(2,1fr)}}}}
  .chart{{border:1px solid {LINE};border-radius:4px;padding:12px 14px}}
  table{{width:100%;border-collapse:collapse;font-size:14px;margin:4px 0;
    font-family:ui-sans-serif,system-ui,sans-serif}}
  td,th{{padding:8px 10px;border-bottom:1px solid {LINE};text-align:left}}
  th{{font-size:11px;letter-spacing:.05em;text-transform:uppercase;color:{FAINT};font-weight:600}}
  td.k{{font-weight:600;white-space:nowrap}}
  .num{{text-align:right;font-variant-numeric:tabular-nums;white-space:nowrap}}
  table.heat td.num{{border-bottom:1px solid #fff}}
  .mini{{display:inline-block;width:70px;height:7px;background:#eef1f4;border-radius:4px;
    margin-right:8px;vertical-align:middle;overflow:hidden}}
  .mini i{{display:block;height:100%;background:{FILL}}}
  .gallery{{display:grid;grid-template-columns:1fr 1fr;gap:16px}}
  @media(max-width:760px){{.gallery{{grid-template-columns:1fr}}}}
  .shot{{margin:0;border:1px solid {LINE};border-radius:4px;overflow:hidden}}
  .shot img{{display:block;width:100%;height:auto}}
  .shot figcaption{{font-family:ui-sans-serif,system-ui,sans-serif;font-size:13px;font-weight:600;
    padding:8px 10px;border-top:1px solid {LINE}}}
  code{{font-family:ui-monospace,Menlo,Consolas,monospace;font-size:12.5px;background:#f3f5f7;
    padding:1px 5px;border-radius:3px}}
  footer{{color:{FAINT};font-family:ui-sans-serif,system-ui,sans-serif;font-size:12.5px;
    padding-bottom:56px}}
"""


def build(cfg: Config, ev: dict, comp: dict) -> str:
    exps = [e for e in ORDER if e in ev]
    n_seeds = len(ev[exps[0]]["seeds"])
    best = max(exps, key=lambda e: ev[e]["test_auc"]["mean"])

    def fact(n, k):
        return f"<div class='fact'><div class='n'>{n}</div><div class='k'>{esc(k)}</div></div>"

    facts = [fact(len(exps) * n_seeds, f"runs ({len(exps)} models × {n_seeds} seeds)")]
    for e in ["image_only", "tabular_only", best, "film_gate"]:
        if e in ev and not (e == "film_gate" and best == "film_gate"):
            facts.append(fact(f"{ev[e]['test_auc']['mean']:.3f}", f"test AUC · {SHORT[e]}"))
    facts = facts[:5]

    gate = ev.get("film_gate", {}).get("test_gate_mean", {}).get("mean")
    gate_txt = (f" Its gate lets on average {gate:.2f} of the clinical modulation through."
                if gate is not None else "")

    return f"""<!doctype html>
<html lang="en"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>Model results (Task 4)</title><style>{CSS}</style></head>
<body>
<header>
  <p class="eyebrow">Task 4 &middot; Training and evaluation</p>
  <h1>Model results</h1>
  <p class="lede">Five models trained on the same leak-free split: two unimodal
  baselines, two simple fusions and the fusion chosen in Task 3. Each model is trained
  with {n_seeds} seeds; the test set is scored once per final model. Metrics are macro
  averages over the 14 findings. Every run is also logged in MLflow
  (<code>mlflow ui --backend-store-uri sqlite:///mlflow.db</code>).</p>
</header>
<main>
  <div class="facts">{''.join(facts)}</div>

  <section><div class="snum">01</div><h2>Test AUC by model</h2>
    <p class="note">Dot = mean over {n_seeds} seeds, black bar = ± one standard deviation.
    The axis starts at 0.60 to make the gaps visible; a random model would score 0.50.</p>
    <div class="chart">{auc_chart(ev, exps)}</div></section>

  <section><div class="snum">02</div><h2>Are the differences real?</h2>
    <p class="note">Difference in test AUC between two models, with a 95&nbsp;% interval
    from a bootstrap that resamples <em>patients</em> (images of one patient are not
    independent). An interval that does not cross zero is a real difference.</p>
    <div class="chart">{forest(comp)}</div></section>

  <section><div class="snum">03</div><h2>What happens when a modality is missing</h2>
    <p class="note">The fusion models are scored again on the test set with one modality
    masked (replaced by the learned "absent" token). Bars start at 0.50.</p>
    {missing_table(ev)}</section>

  <section><div class="snum">04</div><h2>AUC per finding</h2>
    <p class="note">Darker = higher AUC. Findings sorted by the image-only score.</p>
    {per_class_table(ev, exps)}</section>

  <section><div class="snum">05</div><h2>Size and training cost</h2>
    <p class="note">Trainable parameters exclude the frozen DenseNet-121 (about 7&nbsp;M
    parameters, shared by every model that sees the image). Times are on the RTX 4070
    with cached image features. Validation AUC is higher than test AUC because the
    best epoch was picked on validation.</p>
    {cost_table(ev, exps)}</section>

  <section><div class="snum">06</div><h2>Learning curves</h2>
    <p class="note">Loss and validation AUC per epoch, one line per seed. Training stops when the
    validation AUC has not improved for 6 epochs.</p>
    {curves(cfg, exps)}</section>

  <section><div class="snum">07</div><h2>What we conclude</h2>
    <ul class="obj">
      <li>The image carries most of the signal. Clinical data alone is far above chance
      but well below the image.</li>
      <li>{esc(NAME[best])} is the best model and the only one significantly above the
      image-only baseline, by a small margin.</li>
      <li>FiLM + gate, the fusion retained in Task 3, brings no gain over the image alone
      and is significantly below concatenation.{gate_txt}</li>
      <li>Our reading: with a frozen encoder, FiLM can only rescale the final pooled
      features, so there is little left to modulate. The bottleneck is the image
      representation, not the fusion. Next step: fine-tune the encoder and apply FiLM
      inside the network.</li>
    </ul></section>
</main>
<footer>Generated by the DVC stage <code>results_page</code>
(<code>src/reporting/results_page.py</code>) from <code>reports/eval/*.json</code>
and <code>reports/comparison.json</code>.</footer>
</body></html>"""


def run(cfg: Config) -> None:
    with stage_run("results_page", cfg) as rec:
        ev = {}
        for e in ORDER:
            p = cfg.report(f"eval/{e}.json")
            if p.exists():
                ev[e] = json.loads(p.read_text(encoding="utf-8"))
                rec.inputs(p)
        if not ev:
            raise SystemExit("results_page : aucun reports/eval/*.json, lancer evaluate d'abord")
        comp_path = cfg.report("comparison.json")
        comp = json.loads(comp_path.read_text(encoding="utf-8")) if comp_path.exists() else {}
        out = cfg.path("outputs") / "results.html"
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(build(cfg, ev, comp), encoding="utf-8")
        rec.outputs(out)
        rec.stats(models=len(ev))
        print(f"[results_page] wrote {out} ({out.stat().st_size / 1024:.0f} KB)")


def main(argv=None) -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="configs/params.yaml")
    run(load_config(ap.parse_args(argv).config))


if __name__ == "__main__":
    main()
