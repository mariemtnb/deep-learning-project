"""Construit les diapositives de la soutenance : python report/soutenance.py"""
from __future__ import annotations

import json
from pathlib import Path

from PIL import Image
from pptkit import BLUE, BONE, HOT, MUTED, SLATE, TITLE, YELLOW, Deck, rgb
from pptx.enum.shapes import MSO_CONNECTOR
from pptx.util import Inches, Pt

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
robust = json.loads((ROOT / "reports/t5/robustness.json").read_text(encoding="utf-8"))
load = json.loads((ROOT / "reports/t6/load.json").read_text(encoding="utf-8"))
MODELES = ["Image seule", "Clinique seule", "Fusion tardive", "Concaténation", "FiLM + porte"]

d = Deck()


def box(s, x, y, w, h, title, sub, color=BLUE):
    d.film(s, x, y, w, h)
    d.text(s, title, x + .18, y + .2, w - .36, .4, 18, color, True, TITLE)
    d.text(s, sub, x + .18, y + .64, w - .36, h - .7, 15, BONE)


def arrow(s, x1, y1, x2, y2):
    c = s.shapes.add_connector(MSO_CONNECTOR.STRAIGHT, Inches(x1), Inches(y1), Inches(x2), Inches(y2))
    c.line.color.rgb, c.line.width = rgb(SLATE), Pt(2.5)
    ln = c.line._get_or_add_ln()
    ln.append(ln.makeelement("{http://schemas.openxmlformats.org/drawingml/2006/main}tailEnd", {"type": "triangle"}))


# 1
s = d.slide("Radiographie thoracique : les données cliniques aident-elles le modèle ?",
            "Se présenter, puis annoncer la question. La réponse surprend : dans notre cas, non. "
            "Nous montrons comment nous l'avons établi, et le service construit autour du modèle.", dark=True)
s.shapes.title.top, s.shapes.title.height, s.shapes.title.width = Inches(1.5), Inches(2.6), Inches(6.9)
s.shapes.title.text_frame.clear()
d.fill(s.shapes.title.text_frame, "Radiographie thoracique : les données cliniques aident-elles le modèle ?",
       32, "FFFFFF", True, TITLE)
d.text(s, ["Abir Mhamdi, Mariem Tanabene, Nouhe Laaroussi",
           "Encadrante : Aroua Hedhili",
           "Université SESAME, module Deep Learning, 2026-2027"],
       .65, 4.75, 6.2, 1.3, 18, "C9D8DE")
d.film(s, 8.15, .75, 4.6, 4.6, "050B0F")
pic = d.image(s, ROOT / "app/web/public/examples/normal.png", 8.3, .9, 4.3, 4.3)
pic._element.nvPicPr.cNvPr.set("descr", "Radio du thorax normale, jeu NIH ChestX-ray14")
d.mascot(s, "salut", 7.85, 3.0)

# 2
s = d.slide("Un radiologue connaît son patient. Le modèle peut-il en profiter ?",
            "Un radiologue sait si le patient a 25 ou 80 ans et s'il est alité. Nous donnons au modèle l'image "
            "et quatre variables. La question : fait-il mieux que l'image seule, et si oui, pour de bonnes raisons ?")
for i, (b, t) in enumerate([("112 120", "radios de 30 805 patients (NIH ChestX-ray14)"),
                            ("4", "variables cliniques : âge, sexe, vue, rang du cliché dans le suivi"),
                            ("14", "pathologies, plusieurs possibles sur la même radio")]):
    d.card(s, .65 + i * 4.1, 2.0, 3.8, 2.3, b, t)
d.text(s, "La mesure est l'AUC moyenne sur les 14 pathologies : 0,5 pour le hasard, 1 pour un classement parfait.",
       .65, 4.9, 5.6, 1.4, 18)
d.mascot(s, "pense", 11.2, 2.75, "Et si on me demandait mon âge ?", 6.9, 4.85, 3, (.64, .25))

# 3
s = d.slide("Le test officiel contient des patients plus malades que l'entraînement",
            "Le découpage se fait par patient, avec la liste de test officielle. Les patients du test sont plus suivis, "
            "plus souvent alités et plus atteints. Le score de validation est donc optimiste : 0,84 contre 0,81 au test.")
d.chart(s, ["Radios normales", "Vue AP (souvent au lit)", "Pneumothorax"],
        {"Entraînement": [58.6, 34.8, 3.0], "Test officiel": [38.5, 56.6, 10.4]},
        .65, 1.7, 7.6, 5.1, "col", fmt='0.0" %"', lo=0, hi=70)
d.text(s, ["**Découpage par patient.** Un patient a jusqu'à 184 clichés : le même thorax ne doit pas être des deux côtés.",
           "**Contrôles bloquants.** Une fuite de patient, une image manquante ou un âge impossible arrête le pipeline.",
           "**Données déséquilibrées.** Infiltration : 17,7 % des radios. Hernia : 0,2 %."],
       8.7, 2.0, 4, 4.5, 17, gap=16)

# 4
s = d.slide("Les étapes de notre projet",
            "DVC relie données, code et résultats. MLflow garde les essais et le registre des modèles. "
            "La boucle du bas ramène un nouveau modèle en service, sur décision humaine.")
top = [("Données", "Contrôles pandera, découpage par patient, versions DVC"),
       ("Modèles", "5 familles, 40 essais Optuna chacune, 5 graines, MLflow"),
       ("Service", "ONNX, API FastAPI, site web, Docker"),
       ("Surveillance", "Prometheus, Grafana, dérive par modalité")]
for i, (a, b) in enumerate(top):
    box(s, .65 + i * 3.1, 2.0, 2.7, 1.7, a, b)
    if i < 3:
        arrow(s, 3.35 + i * 3.1, 2.85, 3.75 + i * 3.1, 2.85)
box(s, 3.75, 4.75, 5.8, 1.5, "Réentraînement", "Radios ajoutées, comparaison au modèle en place, promotion manuelle",
    YELLOW)
d.mascot(s, "montre", 2.25, 2.6)
arrow(s, 11.3, 3.7, 9.55, 5.3)
arrow(s, 8.2, 4.75, 8.2, 3.7)

# 5
s = d.slide("Nous comparons cinq modèles",
            "Même encodeur DenseNet-121, même tête, mêmes données. FiLM était notre proposition de la Tâche 3 : "
            "la clinique modifie la façon de lire l'image, et la porte dose son apport.")
d.table(s, [["Modèle", "Comment les deux sources se rencontrent", "Rôle"],
            ["Image seule", "La clinique est ignorée", "Référence à battre"],
            ["Clinique seule", "L'image est ignorée", "Plancher"],
            ["Fusion tardive", "Moyenne des probabilités de deux branches", "Fusion sans interaction"],
            ["Concaténation", "Les deux vecteurs sont mis bout à bout", "Fusion simple"],
            ["FiLM + porte", "La clinique amplifie ou atténue chaque canal de l'image", "Notre proposition"]],
        .65, 1.8, 12, [2.2, 6, 2.8], 17, hl=(5,))
d.text(s, "Si une source manque, un vecteur appris la remplace. Tous les modèles acceptent donc une entrée incomplète.",
       .65, 5.3, 5.6, 1.4, 17)
d.mascot(s, "pense", 11.4, 2.6, "Qui va gagner ?", 7.6, 5.2, 2.5, (.68, .25), .7)

# 6
s = d.slide("Affiner l'encodeur sur nos radios apporte 0,07 d'AUC",
            "En Tâche 4, l'encodeur venait d'ImageNet et restait figé : tous les modèles plafonnaient vers 0,74. "
            "En Tâche 5, nous l'avons affiné sur les radios, avec 5 graines. Le gain est le même partout.")
d.chart(s, MODELES, {"Tâche 4, encodeur figé": [.7362, .6372, .7368, .7392, .7352],
                     "Tâche 5, encodeur affiné": [.8112, .6329, .8078, .8105, .8087]},
        .65, 1.75, 9.3, 4.7, "col", ("6F8E9B", YELLOW), lo=.5, hi=.85)
d.text(s, "AUC moyenne sur le test officiel (25 596 radios). L'axe commence à 0,5, le niveau du hasard. "
          "Tâche 4 : 3 graines ; Tâche 5 : 5 graines.", 1.2, 6.58, 9, .6, 13, SLATE)
d.mascot(s, "content", 11.6, 3.2, "+0,07 !", 10.6, 3.0, 2, (0, .8), .7)

# 7
s = d.slide("Avec un bon encodeur, aucune fusion ne bat l'image seule",
            "La concaténation est à égalité : son intervalle contient zéro. Les deux autres sont un peu en dessous. "
            "Ces écarts sont trop petits pour compter en pratique. Le gain de 0,003 vu en Tâche 4 a disparu.")
d.table(s, [["Comparé à l'image seule", "Écart d'AUC", "Intervalle à 95 %", "Conclusion"],
            ["Concaténation", "-0,0004", "[-0,0018 ; +0,0009]", "Pas de différence"],
            ["Fusion tardive", "-0,0016", "[-0,0031 ; -0,0001]", "Légèrement en dessous"],
            ["FiLM + porte", "-0,0018", "[-0,0037 ; -0,0003]", "Légèrement en dessous"]],
        .65, 1.8, 12, [3.4, 2, 3, 3], 18, hl=(1,))
d.text(s, ["**Même budget pour tous.** 40 essais Optuna par famille, puis 5 graines.",
           "**Intervalles par patient.** 500 tirages de patients entiers, car leurs radios se ressemblent.",
           "**Test jamais utilisé pour régler.** Les choix se font sur la validation."],
       .65, 4.35, 6.9, 2.4, 18, gap=12)
d.mascot(s, "bof", 11.2, 2.6, "Égalité !", 8.0, 4.4, 1.8, (.85, .6), .7)

# 8
s = d.slide("La radio contient déjà une bonne partie de la clinique",
            "Nous avons vérifié l'explication. Un modèle linéaire essaie de retrouver la clinique à partir du seul "
            "vecteur image. La vue se lit à coup sûr, le sexe presque toujours. Répéter l'information n'aide pas.")
for i, (b, t) in enumerate([("0,999", "AUC pour retrouver la vue AP ou PA"), ("0,941", "AUC pour retrouver le sexe"),
                            ("9 ans", "d'erreur moyenne pour l'âge"),
                            ("0,59", "de corrélation avec le rang dans le suivi")]):
    d.card(s, .65 + i * 3.08, 2.0, 2.8, 2.2, b, t, YELLOW if i < 2 else BLUE)
d.text(s, "Cette conclusion vaut pour nos quatre variables. Des symptômes ou un bilan sanguin ne se voient pas sur une "
          "radio et pourraient apporter davantage.", .65, 4.85, 5.8, 1.7, 18)
d.mascot(s, "content", 11.2, 2.75, "On voit déjà presque tout !", 7.0, 4.75, 2.7, (.68, .3))

# 9
s = d.slide("L'image et l'encodeur affiné comptent le plus",
            "On part de FiLM + porte et on retire une chose à la fois. Sans pondération des classes, la perte est faible "
            "mais significative. La clinique, FiLM et l'abandon de modalité n'ont pas d'effet mesurable.")
d.chart(s, ["Sans image", "Encodeur figé", "Sans pondération des classes", "Fusion tardive au lieu de FiLM",
            "Sans abandon de modalité", "Sans clinique", "Concaténation au lieu de FiLM"],
        {"Perte": [.1835, .0798, .0020, .0008, .0005, -.0009, -.0013]},
        .65, 1.7, 8.2, 5.0, "bar", fmt="0.000", lo=-.03, hi=.21, title="AUC perdue par rapport au modèle complet")
d.text(s, ["Seules les trois premières pertes sont significatives.",
           "Les valeurs négatives sont de légers gains, dans la marge d'erreur.",
           "**Notre modèle de départ était trop compliqué.**"], 9.2, 2.3, 3.5, 3.6, 18, gap=16)

# 10
s = d.slide("Sans la radio, le modèle ne marche plus",
            "À l'entraînement, nous retirions parfois la clinique, jamais l'image. Sans radio, la concaténation tombe "
            "presque au hasard, sous la clinique seule. Le service refuse donc de conclure dans ce cas.")
miss = robust["missing"]["image"]
d.chart(s, ["0 %", "25 %", "50 %", "75 %", "100 %"],
        {n: [miss[k][q]["mean"] for q in ("0.0", "0.25", "0.5", "0.75", "1.0")]
         for n, k in (("Concaténation", "concat"), ("Fusion tardive", "late"), ("FiLM + porte", "film_gate"))},
        .65, 1.7, 7.4, 5.0, "line", fmt="0.00", lo=.45, hi=.85, labels=False,
        title="AUC selon la part de radios manquantes")
d.card(s, 8.5, 1.9, 4.2, 2.1, "0,518", "AUC de la concaténation sans aucune radio, contre 0,633 pour la clinique seule",
       HOT)
d.card(s, 8.5, 4.3, 4.2, 2.1, "0,81 → 0,67", "avec un bruit à peine visible sur l'image (σ = 0,03) : le défaut à corriger d'abord",
       HOT)

# 11
g = Image.open(ROOT / "reports/plots/t5/gallery.png").convert("RGB")
crop = HERE / "img" / "gradcam.png"
g.crop((0, 0, 540, round(g.height / 2))).save(crop)
s = d.slide("Les cartes de chaleur aident, mais il faut les vérifier",
            "Trois exemples justes. Une carte plausible ne prouve rien, donc nous avons fait trois contrôles. Le service "
            "utilise Grad-CAM pour sa vitesse. L'occlusion est plus fiable mais trop lente pour une réponse immédiate.")
d.film(s, .8, 1.7, 3.9, 5.2, "FFFFFF")
d.image(s, crop, .95, 1.9, 3.6, 4.85)
d.table(s, [["Méthode", "Pointe dans la boîte du radiologue", "Suit bien le modèle ?"],
            ["Grad-CAM", "34 %", "Oui, avec prudence"],
            ["Integrated Gradients", "49 %", "Non, change peu si on détruit le modèle"],
            ["Occlusion", "37 %", "Oui, la plus fiable"], ["Hasard", "8 %", ""]],
        5.3, 1.9, 7.4, [2.3, 2.4, 3], 15, hl=(1,))
d.text(s, ["Le meilleur score sur les boîtes n'est pas la meilleure explication.",
           "Grad-CAM trouve mal les petites lésions : 11 % pour Nodule."], 5.3, 4.8, 7.3, 1.6, 18, gap=12)

# 12
s = d.slide("Notre site web permet d'essayer le modèle",
            "Démonstration ou vidéo ici. Une prédiction avec sa carte, puis l'ajout d'une radio avec description. "
            "Le modèle se trompe parfois sur les exemples proposés ; nous les avons laissés.")
d.film(s, .65, 1.75, 7.7, 4.95, clips=2)
d.image(s, HERE / "img/site_predict.jpg", .8, 1.95, 7.4, 4.6)
p = load["predict"]["1"]
d.text(s, [f"**Temps.** {p['p50_ms']:.0f} ms par prédiction en médiane, sur processeur.",
           "**Vérification.** Le site prévient si l'image ne ressemble pas à une radio du thorax, et ne donne pas de diagnostic sans radio.",
           "**Vie privée.** Le site ne garde pas l'image ni l'âge exact.",
           "**Docker.** Cinq services, publiés après les tests.",
           "**Ajouts.** On peut ajouter des radios, des descriptions et des jeux de données."], 8.7, 1.85, 4, 4.9, 17, gap=13)

# 13
s = d.slide("L'alerte arrive avant que les prédictions changent",
            "Dix fenêtres de 100 requêtes. À partir de la cinquième, les radios s'assombrissent. Les images déclenchent "
            "l'alerte à la fenêtre 7. Les prédictions ne dépassent leur seuil qu'à la fenêtre 10.")
d.chart(s, [str(i) for i in range(1, 11)],
        {"Écart des images (MMD)": [.0049, .0077, .0061, .0068, .0074, .0092, .0148, .0180, .0332, .0800],
         "Seuil d'alerte": [.0098] * 10}, .65, 1.7, 7.8, 5.0, "line", (BLUE, HOT), "0.00", 0, .09, False,
        title="Fenêtres de 100 requêtes, radios assombries dès la 5e")
d.card(s, 8.9, 1.9, 3.8, 2.1, "Fenêtre 7", "alerte sur les images, à 70 % de luminosité")
d.card(s, 8.9, 4.3, 3.8, 2.1, "Fenêtre 10", "alerte sur les prédictions, à 40 % de luminosité", HOT)

# 14
s = d.slide("Le réentraînement marche, mais ne corrige pas ce problème",
            "Nous avons ajouté 3 000 radios assombries. Le nouveau modèle passe les règles mais ne regagne presque rien. "
            "Le défaut vient de l'encodeur, que la boucle ne réentraîne pas.")
d.table(s, [["AUC au test", "Radios normales", "Radios assombries de moitié"],
            ["Modèle en place", "0,8102", "0,7946"], ["Modèle réentraîné", "0,8100", "0,7955"]],
        .65, 1.8, 12, [4, 3, 4], 18)
d.text(s, "Un nouveau modèle doit respecter trois règles, puis une personne décide :", .65, 3.5, 12, .5, 18)
for i, (b, t) in enumerate([("0,002", "de perte d'AUC au plus"), ("0,03", "de perte au plus sur la pire pathologie"),
                            ("0,01", "de hausse au plus de l'erreur de calibration")]):
    d.card(s, .65 + i * 3.15, 4.4, 2.95, 1.9, b, t)
d.mascot(s, "triste", 11.6, 2.5, "Toujours trop sombre...", 10.4, 3.75, 2.5, (0, .8), .8)

# 15
s = d.slide("Ce modèle ne doit pas servir à un diagnostic",
            "Le dire clairement. Une pathologie manquée retarde un soin, une fausse alerte entraîne des examens inutiles. "
            "Les scores changent selon le groupe : les moins de 30 ans et les patients alités sont moins bien servis.")
d.chart(s, ["Première radio", "30 à 60 ans", "Vue PA", "60 ans et plus", "Suivi de 10 radios et plus",
            "Vue AP (alité)", "Moins de 30 ans"], {"AUC": [.871, .824, .823, .812, .794, .792, .778]},
        .65, 1.7, 6.6, 5.0, "bar", lo=.7, hi=.9, title="AUC du modèle par groupe de patients (axe à partir de 0,70)")
d.text(s, ["**Il rate des malades.** Il trouve seulement 26 % des cas de Pneumonia au test.",
           "**Un seul hôpital.** Rien ne garantit ces scores ailleurs.",
           "**Étiquettes automatiques.** Extraites des comptes rendus, avec des erreurs connues.",
           "**Aucune validation médicale.** Ni radiologue, ni étude clinique."], 7.7, 1.65, 5, 3.4, 17, gap=9)
d.mascot(s, "stop", 11.8, 2.1, "Demandez à un médecin !", 7.8, 5.75, 2.7, (.66, .1))

# 16
s = d.slide("Ce que nous retenons", "Reprendre la question du début et y répondre. Puis ouvrir aux questions.", dark=True)
for i, (a, b) in enumerate([
        ("La fusion n'a pas aidé ici", "On retrouve déjà une grande partie de nos quatre variables sur la radio."),
        ("L'encodeur a le plus aidé", "+0,07 d'AUC, plus de vingt fois le gain de fusion mesuré en Tâche 4."),
        ("La suite", "Entraîner avec des images abîmées, puis utiliser des données qui ne se voient pas sur la radio : "
                     "symptômes, température, prise de sang.")]):
    d.text(s, a, .65, 1.75 + i * 1.5, 7.6, .5, 24, YELLOW, True, TITLE)
    d.text(s, b, .65, 2.25 + i * 1.5, 7.4, .9, 18, BONE)
d.text(s, "github.com/mariemtnb/deep-learning-project", .65, 6.6, 7, .4, 16, MUTED)
d.mascot(s, "salut", 10.9, 4.6, "Des questions ?", 8.9, 1.55, 2.7, (.2, .85), .8)

d.save(HERE / "soutenance.pptx")
print("écrit : soutenance.pptx")
