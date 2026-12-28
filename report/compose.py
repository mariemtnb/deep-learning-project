"""Assemble rapport_tache5.html et rapport_final.html : tous les chiffres viennent de reports/.

    python report/compose.py && python report/build_report.py rapport_tache5 rapport_final
"""
from __future__ import annotations

import html
import json
import re
from pathlib import Path

HERE = Path(__file__).resolve().parent
REP = HERE.parent / "reports"
NOM = {"image_only": "Image seule", "tabular_only": "Clinique seule", "late": "Fusion tardive",
       "concat": "Concaténation", "film_gate": "FiLM + porte"}
FAMS = list(NOM)


def load(name):
    return json.loads((REP / f"{name}.json").read_text(encoding="utf-8"))


def f(v, d=3):
    if v is not None and v == v and round(v, d) == 0:
        v = 0.0
    return "" if v is None or v != v else f"{v:.{d}f}".replace(".", ",")


def sg(v, d=4):
    s = f"{v:+.{d}f}"
    if not s.strip("+-0."):
        s = s[1:]                                          # pas de « -0,0000 »
    return s.replace(".", ",")


def pc(v, d=0):
    return f"{100 * v:.{d}f} %".replace(".", ",")


def ic(x, d=4):
    return f"[{sg(x[0], d)} ; {sg(x[1], d)}]"


def nb(v):
    return f"{v:,}".replace(",", " ")


def tab(head, rows, hl=None, left=1):
    """hl : indices des lignes à mettre en avant ; left : nombre de colonnes de texte."""
    c = lambda i: "" if i < left else ' class="n"'  # noqa: E731
    h = "".join(f"<th{c(i)}>{x}</th>" for i, x in enumerate(head))
    b = "".join(f'<tr{" class=hl" if hl and k in hl else ""}>'
                + "".join(f"<td{c(i)}>{x}</td>" for i, x in enumerate(r)) + "</tr>"
                for k, r in enumerate(rows))
    return f"<table><tr>{h}</tr>{b}</table>"


def fig(path, caption, width=100):
    if not (HERE / path).resolve().exists():
        raise FileNotFoundError(path)
    return (f'<div class="fig"><img src="{path}" style="width:{width}%">'
            f'<div class="fig-cap">{caption}</div></div>')


def md(text: str) -> str:
    """Le sous-ensemble de Markdown utilisé par nos fiches (titres, listes, tableaux, gras)."""
    def inline(s):
        s = html.escape(s, quote=False)
        s = re.sub(r"`([^`]+)`", r"<code>\1</code>", s)
        return re.sub(r"\*\*([^*]+)\*\*", r"<b>\1</b>", s)
    out, para, lst, rows, pre, kind = [], [], [], [], None, ["ul"]

    def flush():
        if para:
            out.append("<p>" + inline(" ".join(para)) + "</p>")
            para.clear()
        if lst:
            out.append(f"<{kind[0]}>" + "".join(f"<li>{inline(x)}</li>" for x in lst) + f"</{kind[0]}>")
            lst.clear()
        if rows:
            cells = [[inline(q.strip().replace("&#124;", "|")) for q in
                      re.split(r"(?<!`)\|(?!`)", r.strip().strip("|"))] for r in rows]
            b = "".join("<tr>" + "".join(f"<td>{q}</td>" for q in r) + "</tr>" for r in cells[2:])
            h = "".join(f"<th>{q}</th>" for q in cells[0]) if any(cells[0]) else ""
            out.append(f"<table><tr>{h}</tr>{b}</table>" if h else f"<table>{b}</table>")
            rows.clear()
    for ln in text.splitlines():
        if ln.startswith("```"):
            flush()
            if pre is None:
                pre = []
            else:
                out.append("<pre>" + html.escape("\n".join(pre)) + "</pre>")
                pre = None
        elif pre is not None:
            pre.append(ln)
        elif m := re.match(r"(#+) (.*)", ln):
            flush()
            out.append(f"<h{min(len(m[1]) + 1, 3)}>{inline(m[2])}</h{min(len(m[1]) + 1, 3)}>")
        elif ln.startswith("|"):
            if not rows:
                flush()
            rows.append(ln)
        elif m := re.match(r"(?:[-*]|(\d+)\.) ", ln):
            if not lst:
                flush()
                kind[0] = "ol" if m[1] else "ul"
            lst.append(ln[m.end():])
        elif lst and ln.startswith("  "):
            lst[-1] += " " + ln.strip()
        elif not ln.strip():
            flush()
        else:
            if rows or lst:
                flush()
            para.append(ln.strip())
    flush()
    return "\n".join(out)


def cut(name, start, end):
    """Extrait d'un rapport précédent, entre deux titres."""
    s = (HERE / f"{name}.html").read_text(encoding="utf-8")
    i = s.index(start)
    return s[i:s.index(end, i)]


COMPACT = """body { font-size: 9.6pt; line-height: 1.33; } h1 { margin-top: 9pt; }
table { font-size: 8.4pt; margin: 4pt 0 6pt; } th, td { padding: 2.1pt 5pt; } .fig { margin: 4pt 0 6pt; }
table:not(:has(tr:nth-child(10))) { break-inside: auto; }
.fig img { max-height: 46mm; object-fit: contain; } .fig img[src*="gallery"] { max-height: 125mm; }
.fig img[src*="confusion"] { max-height: 70mm; }
"""


def page(title, sub, tag, toc, body, compact=False):
    css = cut("rapport_tache4", "<style>", "</style>") + """
h1.new { break-before: page; } table:not(:has(tr:nth-child(10))) { break-inside: avoid; }
tr:nth-child(-n+3), tr:nth-last-child(2) { break-after: avoid; } .fig img { max-height: 225mm; }
.shots { display:grid; grid-template-columns:1fr 1fr; gap:6pt; } .shots img { width:100%; border:.6pt solid #c9d3dc; }
</style>"""
    if compact:
        css = css.replace("</style>", COMPACT + "</style>")
    items = "".join(f"<div>{t}</div>" for t in toc)
    return f"""<!doctype html><html lang="fr"><head><meta charset="utf-8"><title>{sub}</title>{css}</head><body>
<section class="cover">
  <div class="top">Université SESAME · Module Deep Learning · Projet en équipe · A.U. 2026-2027</div>
  <div><span class="t">{title}</span><div class="sub">{sub}</div>
    <table><tr><td><b>Équipe</b></td><td>{{{{AUTEURS}}}}</td></tr>
      <tr><td><b>Encadrante</b></td><td>Aroua Hedhili</td></tr>
      <tr><td><b>Dépôt</b></td><td>{{{{DEPOT}}}} (tag <code>{tag}</code>)</td></tr>
      <tr><td><b>Date</b></td><td>Décembre 2026</td></tr></table></div>
  <div class="toc"><div><b>Sommaire</b></div>{items}</div>
</section>
<div style="break-before: page"></div>
{body}
</body></html>"""


def fill(body: str, blocks: dict) -> str:
    """Remplace {{CLE}}. Une clé inconnue arrête tout : pas de trou dans un PDF."""
    out = re.sub(r"\{\{([A-Z0-9_]+)\}\}",
                 lambda m: blocks.get(m[1], m[0]), body)
    left = set(re.findall(r"\{\{([A-Z0-9_]+)\}\}", out)) - {"AUTEURS", "DEPOT", "DATE"}
    if left:
        raise KeyError(f"emplacements vides : {sorted(left)}")
    return out


def src(*names) -> str:
    return "\n".join((HERE / "src" / f"{n}.html").read_text(encoding="utf-8") for n in names)


def refs() -> str:
    s = (HERE / "rapport_tache3.html").read_text(encoding="utf-8")
    i = s.index("<h2>Références</h2>")
    return "<h1>Références</h1>" + s[i + len("<h2>Références</h2>"):s.index("</ol>", i) + 5]


def fiche(name: str) -> str:
    """Fiche Markdown de docs/, sans son titre principal, pour une annexe."""
    t = (HERE.parent / "docs" / f"{name}.md").read_text(encoding="utf-8")
    return md(t.split("\n", 1)[1])


def tache5(b: dict) -> str:
    body = "\n".join([
        src("t5_rappel"), "<h1>2. Protocole d'évaluation</h1>", src("t5_methode"),
        "<h1>3. Optimisation des hyperparamètres</h1>", src("t5_optuna"),
        "{{FIG_SEARCH}}", "{{OPTUNA_BEST}}", "{{OPTUNA_IMP}}", src("t5_lecture"),
        src("r3_resultats", "r4_ablation", "r5_robustesse", "r6_explicabilite", "r7_choix",
            "t5_conclusion"),
        '<h1 class="new">Annexe. Fiche du modèle</h1>', fiche("MODEL_CARD")])
    toc = ["1. Objectif et point de départ", "2. Protocole d'évaluation", "3. Optimisation",
           "4. Résultats", "5. Ablation", "6. Robustesse", "7. Explicabilité",
           "8. Choix du modèle final", "9. Conclusion", "Annexe. Fiche du modèle"]
    return page("Tâche 5", "Réglages, évaluation, ablation, robustesse et explicabilité",
                "task5", toc, sans_tirets(fill(body, b)), compact=True)


def demote(body: str, num: str) -> str:
    """Un chapitre de la Tâche 5 devient la section `num` du rapport final."""
    body = re.sub(r"<h1[^>]*>\d+\. ([^<]*)</h1>", rf"<h2>{num} \1</h2>",
                  re.sub(r"<h2>\d\.\d ([^<]*)</h2>", r"<h3>\1</h3>", body))
    return body.replace("(section 2.3)", "(section 6.1)").replace("(section 8)", "(section 6.7)")


def final(b: dict) -> str:
    archi = cut("rapport_tache3", '<div class="fig">\n<svg viewBox="0 0 720 300"', '<div class="fig-cap">Figure 2')
    archi += ('<div class="fig-cap">FiLM + porte, notre modèle de la Tâche 3. Les tailles sont '
              "celles du départ. Nous les avons réglées en Tâche 5.</div></div>")
    formel = cut("rapport_tache3", '<div class="eq">\n<i>F</i>', "<p>Deux détails")
    formel += ("<p>Au départ, W<sub>f</sub> vaut zéro, donc F′ = F et le modèle lit l'image normalement. La porte g agit "
               "seulement sur la clinique, l'image passe toujours. La moyenne de g montre combien la clinique est utilisée.</p>")
    algo = cut("rapport_tache3", "<pre>Entrées : batch", "<h2>5.4 ")
    f5 = src("f5_modeles").replace("<h2>5.2 ", archi + "<h3>Les calculs</h3>" + formel
                                   + "<h2>5.2 ", 1)
    f5 = f5.replace("<h2>5.4 ", "<h3>Pseudo-algorithme (valeurs de départ, Tâche 3)</h3>" + algo + "<h2>5.4 ", 1)
    legende = "Moyenne sur 3 graines, test officiel (25 596 images).</p>"
    f5 = f5.replace(legende, legende + fig(
        "../reports/plots/film_gate/learning_curves.png",
        "Tâche 4, FiLM + porte : courbes d'apprentissage des 3 graines", 80), 1)
    six = ["<h1>6. Évaluation, robustesse et explicabilité (Tâche 5)</h1>",
           demote("<h1>2. Protocole</h1>" + src("t5_methode"), "6.1"),
           demote("<h1>3. Optimisation des hyperparamètres</h1>" + src("t5_optuna") + "{{FIG_SEARCH}}{{OPTUNA_IMP}}"
                  + src("t5_lecture"), "6.2")]
    for n, name in enumerate(("r3_resultats", "r4_ablation", "r5_robustesse", "r6_explicabilite",
                              "r7_choix"), 3):
        six.append(demote(src(name), f"6.{n}"))
    body = "\n".join([
        src("f1_intro", "f2_donnees", "f3_architecture"), src("f4_etat_art"), f5, *six,
        src("f7_deploiement", "f8_responsable", "f9_bilan"),
        '<h1 class="new">Annexe A. Fiche du modèle</h1>', fiche("MODEL_CARD"),
        '<h1 class="new">Annexe B. Fiche de données</h1>', fiche("DATA_CARD"),
        src("fa_guide"), refs()])
    toc = ["1. Introduction et problématique", "2. Données", "3. Architecture DataOps et MLOps",
           "4. État de l'art de la fusion multimodale", "5. Modèles et entraînement",
           "6. Évaluation, robustesse et explicabilité", "7. Déploiement et MLOps",
           "8. IA responsable, éthique et confidentialité", "9. Bilan critique, limites et perspectives",
           "Annexes : fiche du modèle, fiche de données, guide de reproduction, références"]
    b = {**b, "SCHEMA": src("schema"), "REPARTITION": repartition()}
    return page("Diagnostic assisté sur radiographie thoracique",
                "Fusion d'images et de données cliniques, de la donnée au service", "v1.0", toc,
                sans_tirets(fill(fill_once(body, b), b)))


def sans_tirets(t: str) -> str:
    """Un seul tiret, celui du clavier, dans tout le rapport."""
    return t.replace("−", "-").replace("–", "-").replace("—", "-")


def fill_once(body: str, b: dict) -> str:
    return re.sub(r"\{\{([A-Z0-9_]+)\}\}", lambda m: b.get(m[1], m[0]), body)


def repartition() -> str:
    """Un tableau membre x tâche, lu dans report/meta.yaml."""
    import yaml
    r = yaml.safe_load((HERE / "meta.yaml").read_text(encoding="utf-8"))["repartition"]
    noms = list(r)
    return tab(["Tâche", *noms], [[t, *[r[n][t] for n in noms]] for t in r[noms[0]]], left=9)


def main() -> None:
    import blocks
    b = {**blocks.all_t5(), **blocks.all_t6()}
    for name, make in (("rapport_tache5", tache5), ("rapport_final", final)):
        (HERE / f"{name}.html").write_text(make(b), encoding="utf-8", newline="\n")
        print("écrit :", name)


if __name__ == "__main__":
    main()
