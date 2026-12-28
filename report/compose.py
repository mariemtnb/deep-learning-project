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
    return "–" if v is None or v != v else f"{v:.{d}f}".replace(".", ",").replace("-", "−")


def sg(v, d=4):
    return f"{v:+.{d}f}".replace(".", ",").replace("-", "−")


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
    out, para, lst, rows, pre = [], [], [], [], None

    def flush():
        if para:
            out.append("<p>" + inline(" ".join(para)) + "</p>")
            para.clear()
        if lst:
            out.append("<ul>" + "".join(f"<li>{inline(x)}</li>" for x in lst) + "</ul>")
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
        elif re.match(r"[-*] ", ln):
            if not lst:
                flush()
            lst.append(ln[2:])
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


def page(title, sub, tag, toc, body, pages_first=True):
    css = cut("rapport_tache4", "<style>", "</style>") + """
.shots { display:grid; grid-template-columns:1fr 1fr; gap:6pt; } .shots img { width:100%; border:.6pt solid #c9d3dc; }
</style>"""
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


def etat_art() -> str:
    """Section 3 du rapport de la Tâche 3, renumérotée en section 4."""
    s = cut("rapport_tache3", "<h1>3. ", "<h1>4. ")
    return re.sub(r"(<h[12]>)3\.", r"\g<1>4.", s)


def refs() -> str:
    s = (HERE / "rapport_tache3.html").read_text(encoding="utf-8")
    i = s.index("<h2>Références</h2>")
    return "<h1>Références</h1>" + s[i + len("<h2>Références</h2>"):s.index("</ol>", i) + 5]
