"""Tableaux et figures des rapports, lus dans reports/. Aucun chiffre n'est tapé à la main."""
from __future__ import annotations

import html

import compose as k
from compose import FAMS, NOM, f, fig, ic, nb, pc, sg, tab

P5, P6 = "../reports/plots/t5/", "../reports/plots/t6/"
PLEIN = {"lr": "Taux d'apprentissage", "batch_size": "Taille de lot",
         "weight_decay": "Décroissance", "dropout": "Dropout", "dim": "Dimension de fusion",
         "tab_dim": "Dimension clinique", "encoder": "Encodeur",
         "p_mod": "Abandon de la clinique", "aux_weight": "Poids auxiliaire"}
PAIRE = "{} − {}"
LARGEUR = {"FIG_CONF": 50, "FIG_ROC": 78, "FIG_REL": 68, "FIG_ABL": 70, "FIG_MISS": 78,
           "FIG_SHAP": 72, "FIG_GAL": 66}


def val(x):
    if isinstance(x, dict):
        return " / ".join(val(v) for v in x.values())
    if isinstance(x, float):
        if abs(x) >= 1e-3:
            return f"{x:.2g}".replace(".", ",")
        m, e = f"{x:.1e}".split("e")
        return f"{m.replace('.', ',')}·10<sup>−{abs(int(e))}</sup>"
    return {"finetuned": "affiné", "imagenet": "figé"}.get(x, str(x))


def pval(p):
    return "–" if p is None else "&lt; 0,001" if p < .001 else f(p, 3)


def search():
    s = k.load("t5/search")
    keys = [q for q in PLEIN if any(q in s[m]["best"] for m in s)]
    done = {m: sum(t["state"] == "COMPLETE" for t in s[m]["trials"]) for m in s}
    best = tab(["", *[NOM[m] for m in s]],
               [[PLEIN[q], *[val(s[m]["best"].get(q, "–")) for m in s]] for q in keys]
               + [["<b>AUC de validation</b>", *[f"<b>{f(s[m]['best_val_auc'], 4)}</b>" for m in s]],
                  ["Essais complets / élagués",
                   *[f"{done[m]} / {len(s[m]['trials']) - done[m]}" for m in s]],
                  ["Durée (min)", *[f(s[m]["duration_s"] / 60, 1) for m in s]]])
    imp = tab(["Importance", *[NOM[m] for m in s]],
              [[PLEIN[q], *[pc(s[m]["importance"][q]) if q in s[m]["importance"] else "–"
                            for m in s]] for q in keys]) if any(s[m]["importance"] for m in s) else ""
    return {"OPTUNA_BEST": best, "OPTUNA_IMP": imp}


def protocol():
    p = k.load("t5/protocol")
    r, t = p["families"], p["tests"]
    top = max(FAMS, key=lambda m: sum(r[m]["val_auc"]))
    main = tab(["Modèle", "AUC val.", "AUC test", "AP test", "AUC de l'ensemble [IC 95 %]"],
               [[NOM[m], f(sum(r[m]["val_auc"]) / len(r[m]["val_auc"]), 4),
                 f"{f(r[m]['auc_mean'], 4)} ± {f(r[m]['auc_std'], 4)}",
                 f"{f(r[m]['ap_mean'], 4)} ± {f(r[m]['ap_std'], 4)}",
                 f"{f(r[m]['ensemble_auc'], 4)} [{f(r[m]['ci95'][0], 4)} ; {f(r[m]['ci95'][1], 4)}]"]
                for m in FAMS], {FAMS.index(top)})

    def row(key, d):
        a, b = key.split("_vs_")
        sig = d["ci95"][0] > 0 or d["ci95"][1] < 0
        n = sum(m["p_holm"] < .05 for m in d["mcnemar"].values())
        return [PAIRE.format(NOM[a], NOM[b].lower()), sg(d["diff"]), ic(d["ci95"]),
                "oui" if sig else "non", pval(d["wilcoxon_p"]), f"{n} / {len(d['mcnemar'])}"]
    tests = tab(["Comparaison", "Écart d'AUC", "IC 95 % (patients)", "Significatif",
                 "Wilcoxon p", "Classes McNemar"], [row(a, d) for a, d in t.items()])
    cls = sorted(r[top]["auc_per_class"], key=lambda q: -(r[top]["auc_per_class"][q] or 0))
    per = tab(["Pathologie", *[NOM[m] for m in FAMS]],
              [[q, *[f(r[m]["auc_per_class"][q]) for m in FAMS]] for q in cls])
    ece = tab(["Modèle", "ECE brute", "ECE après calibration"],
              [[NOM[m], f(r[m]["ece_raw"], 4), f(r[m]["ece_calibrated"], 4)] for m in FAMS])
    b = p["errors"]["best"]
    sub = tab(["Sous-groupe", "Images", "Prévalence", "Image seule", NOM[b]],
              [[html.escape(n), nb(d["n"]), pc(d["prevalence"], 1), f(d["image_only"]), f(d[b])]
               for n, d in p["subgroups"].items()])
    e = p["errors"]
    err = tab(["Désaccord entre modalités", "faible", "2", "3", "fort"],
              [["Taux d'erreur moyen", *[pc(v, 1) for v in e["error_by_disagreement_quartile"]]]])
    nf = e["error_by_n_findings"]
    err2 = tab(["Pathologies sur l'image", *[q if q != "4" else "4 et +" for q in nf]],
               [["Taux d'erreur moyen", *[pc(v, 1) for v in nf.values()]]])
    conf = tab(["Type", "Pathologie", "p", "Étiquettes", "Âge, sexe, vue, suivi"],
               [[lab, c["classe"], f(c["p"], 2), c["labels"].replace("|", ", "),
                 f"{c['age']}, {c['sexe']}, {c['vue']}, {c['suivi']}"]
                for key, lab in (("faux_positifs", "Faux positif"), ("faux_negatifs", "Faux négatif"))
                for c in e["confident_errors"][key][::3][:4]], left=5)
    return {"RES_MAIN": main, "RES_TESTS": tests, "RES_CLASSES": per, "RES_ECE": ece,
            "RES_SUB": sub, "RES_ERR": err + err2, "RES_CONF": conf}


def ablation():
    a = k.load("t5/ablation")
    pr = k.load("t5/probe")
    probe = tab(["Variable clinique", "Ce que la sonde retrouve dans la radio", "Repère"],
                [["Vue AP ou PA", f"AUC {f(pr['vue']['auc'])}", "0,5 = hasard"],
                 ["Sexe", f"AUC {f(pr['sexe']['auc'])}", "0,5 = hasard"],
                 ["Âge", f"erreur moyenne de {f(pr['age']['mae'], 1)} ans, corrélation {f(pr['age']['corr'], 2)}",
                  "corrélation 0 = hasard"],
                 ["Suivi (log)", f"corrélation {f(pr['suivi']['corr'], 2)}", "corrélation 0 = hasard"]], left=3)
    return {"PROBE": probe, "ABLATION": tab(["Variante", "AUC test", "Écart", "IC 95 %", "Significatif"],
                            [[q["name"], f"{f(q['auc_mean'], 4)} ± {f(q['auc_std'], 4)}",
                              "–" if i == 0 else sg(q["diff_ensemble"]), "–" if i == 0 else ic(q["ci95"]),
                              "–" if i == 0 else "oui" if q["significant"] else "non"]
                             for i, q in enumerate(a["rows"])], {0})}


def robustness():
    r = k.load("t5/robustness")
    out = {}
    for m, key in (("image", "MISS_IMG"), ("tabular", "MISS_TAB")):
        d = r["missing"][m]
        rates = list(next(iter(d.values())))
        out[key] = tab(["Part manquante", *[pc(float(q)) for q in rates]],
                       [[NOM[x], *[f(v["mean"]) for v in d[x].values()]] for x in d])
    lab = {"flou": "Flou (σ, px)", "bruit": "Bruit (σ)", "occlusion": "Occlusion (part)",
           "assombrissement": "Luminosité (facteur)", "jpeg": "JPEG (qualité)"}
    rows = [[lab[c], NOM[m], *[f(v) for v in d.values()]] for c, e in r["image"].items()
            for m, d in e.items() if m in ("image_only", "concat", "film_gate")]
    out["CORR"] = tab(["Corruption", "Modèle", "0", "1", "2", "3", "4"], rows, left=2)
    mm = r["mismatch"]
    out["MISMATCH"] = tab(["", *[NOM[m] for m in mm]],
                          [[t, *[f(mm[m][q]["mean"]) for m in mm]] for q, t in
                           (("auc_coherent", "AUC, paires cohérentes"),
                            ("auc_image_labels", "AUC, clinique d'un autre patient"),
                            ("auc_clinic_labels", "AUC contre les étiquettes de cet autre patient"),
                            ("corr_with_image_only_view", "Corrélation avec la sortie « image seule »"),
                            ("corr_with_clinic_only_view", "Corrélation avec la sortie « clinique seule »"))])
    out["SHIFT"] = tab(["Radios pédiatriques", "Images", "Pneumonia", "Consolidation", "Infiltration"],
                       [[NOM[m], d["n"], f(d["auc_pneumonia"]), f(d["auc_consolidation"]),
                         f(d["auc_infiltration"])] for m, d in r["shift"].items()]) if r["shift"] else ""
    return out


def explain():
    e = k.load("t5/explain")
    m = e["modality"]
    em = e["emap"]
    out = {"EMAP": tab(["Modèle", "AUC du modèle", "AUC sans interaction (EMAP)", "Part d'interaction"],
                       [[NOM[q], f(d["auc_model"], 4), f(d["auc_emap"], 4),
                         pc(d["interaction_share"], 1)] for q, d in em.items()])}
    t = e["tabular"]
    out["TAB_SHAP"] = tab(["Variable", "|Shapley| moyen (logit)", "Perte d'AUC si mélangée"],
                          [[q, f(v), f(t["permutation_auc_drop"][q], 4)]
                           for q, v in t["mean_abs_shap"].items()])
    fd = e["fidelity"]
    out["FIDEL"] = tab(["Méthode", "Suppression ↓", "IC de l'écart au hasard", "Insertion ↑",
                        "IC de l'écart au hasard"],
                       [[q, f(d["auc_del"]), ic(d["del_vs_random_ci95"], 3) if "del_vs_random_ci95" in d else "–",
                         f(d["auc_ins"]), ic(d["ins_vs_random_ci95"], 3) if "ins_vs_random_ci95" in d else "–"]
                        for q, d in fd.items() if q != "n"])
    s = e["sanity"]
    steps = list(next(iter(s.values())))
    out["SANITY"] = tab(["Couches rendues aléatoires", *steps],
                        [[q, *[f(v, 2) for v in d.values()]] for q, d in s.items()])
    lo = e.get("localisation") or {}
    if lo:
        ms = [q for q in lo if q not in ("n_boxes", "hasard", "par_classe")]
        out["LOCAL"] = tab(["Pathologie", *ms],
                           [["<b>Toutes</b>", *[f"<b>{pc(lo[q])}</b>" for q in ms]]]
                           + [[c, *[pc(d[q]) for q in ms]] for c, d in lo["par_classe"].items()])
    out["_modality_keys"] = str(list(m))
    return out


def selection():
    s = k.load("t5/selection")
    c = s["candidates"]
    out = {"SEL_CAND": tab(["Fusion", "AUC val.", "AUC val., 50 % manquant", "Paramètres de la tête",
                            "Critère 1", "Critère 2", "Choix"],
                           [[NOM[m], f"{f(d['val_auc'], 4)} ± {f(d['val_std'], 4)}",
                             f(d["val_auc_missing50"], 4), nb(d["head_params"]),
                             "oui" if m in s["kept_after_auc"] else "non",
                             "oui" if m in s["kept_after_missing"] else "non",
                             "<b>retenu</b>" if m == s["family"] else ""] for m, d in c.items()])}
    lat, q, mb = s["latency"], s["quantization"], s["size_mb"]
    rows = [["ONNX, CPU", f(lat["onnx_cpu"]["p50_ms"], 1), f(lat["onnx_cpu"]["p95_ms"], 1),
             f(mb["encoder_fp32"] + mb["head"], 1)]]
    if "torch_gpu" in lat:
        rows.append(["PyTorch, GPU", f(lat["torch_gpu"]["p50_ms"], 1), f(lat["torch_gpu"]["p95_ms"], 1), "–"])
    rows.append(["Encodeur int8, CPU", f(q["p50_ms"], 1), f(q["p95_ms"], 1), f(q["size_mb"], 1)])
    out["SEL_LAT"] = tab(["Version", "p50 (ms)", "p95 (ms)", "Taille (Mo)"], rows)
    return out


def figures():
    g = {"FIG_SEARCH": ("search_history", "Historique de la recherche pour chaque famille"),
         "FIG_ROC": ("roc_pr", "Courbes ROC et précision-rappel, six classes les plus fréquentes"),
         "FIG_CONF": ("confusion", "Spécificité, sensibilité et précision par pathologie, aux seuils choisis sur la validation"),
         "FIG_REL": ("reliability", "Diagrammes de fiabilité, avant et après calibration"),
         "FIG_SUB": ("subgroups", "AUC par sous-groupe"),
         "FIG_ABL": ("ablation", "Écart d'AUC de chaque variante au modèle complet"),
         "FIG_MISS": ("robust_missing", "AUC selon la part de modalité manquante"),
         "FIG_CORR": ("robust_image", "AUC selon l'intensité des corruptions de l'image"),
         "FIG_CTAB": ("robust_tabular", "AUC selon la part de données cliniques corrompues"),
         "FIG_SHAP": ("modality_shapley", "Contribution de Shapley de chaque modalité, par pathologie"),
         "FIG_TSHAP": ("tabular_shap", "Importance des variables cliniques"),
         "FIG_FID": ("fidelity", "Suppression et insertion des zones désignées par chaque méthode"),
         "FIG_SAN": ("sanity", "Similarité des cartes quand les poids sont rendus aléatoires"),
         "FIG_GAL": ("gallery", "Exemples d'explications, prédictions justes et fausses")}
    return {n: (P5 + p + ".png", cap) for n, (p, cap) in g.items()}


def all_t5() -> dict:
    out = {}
    for fn in (search, protocol, ablation, robustness, explain, selection):
        out.update(fn())
    out.update({n: fig(p, cap, LARGEUR.get(n, 100)) for n, (p, cap) in figures().items() if (k.HERE / p).resolve().exists()})
    return out


def all_t6() -> dict:
    s, ld = k.load("t5/selection"), k.load("t6/load")
    run, loop = k.load("t6/drift_run"), k.load("t6/drift_loop")
    p = ld["predict"]
    perf = tab(["Charge", "p50 (ms)", "p95 (ms)", "Débit (requêtes/s)"],
               [[f"/predict, {n} client{'s' if n != '1' else ''}", f(d["p50_ms"], 0), f(d["p95_ms"], 0),
                 f(d["req_per_s"], 0)] for n, d in p.items()]
               + [["/explain, 1 client", f(ld["explain"]["p50_ms"], 0), f(ld["explain"]["p95_ms"], 0), "–"]])
    rows = []
    for w in run["windows"]:
        c = {q["name"]: q for q in w["checks"]}
        rows.append([w["window"], pc(w["brightness"]), f(c["image_mmd"]["value"], 4),
                     f(c["prediction_psi"]["value"]), "<b>alerte</b>" if w["alert"] else "non"])
    lim = {q["name"]: q["limit"] for q in run["windows"][0]["checks"]}
    der = tab(["Fenêtre", "Luminosité", f"MMD des images (seuil {f(lim['image_mmd'], 4)})",
               f"PSI des prédictions (seuil {f(lim['prediction_psi'])})", "État"], rows)
    c, q = loop["champion"], loop["challenger"]
    bcl = tab(["AUC macro (test)", "Radios normales", "Radios assombries de moitié"],
              [["Champion", f(c["auc_normal"], 4), f(c["auc_dark"], 4)],
               ["Challenger", f(q["auc_normal"], 4), f(q["auc_dark"], 4)]])
    return {"ONNX_DIFF": f"Écart maximal de {f(s['onnx_max_abs_diff'])} sur les scores de 64 radios de test, "
                         "dont une partie vient des vecteurs en cache, arrondis en demi-précision.",
            "PERF": perf, "TAB_DERIVE": der, "TAB_BOUCLE": bcl,
            "FIG_DERIVE": fig(P6 + "drift.png", "Scénario de dérive : les radios s'assombrissent "
                              "à partir de la 5<sup>e</sup> fenêtre", 82)}
