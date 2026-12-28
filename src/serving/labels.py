"""Propose des étiquettes à partir de la description d'une radio (anglais ou français).

Règles simples : mots-clés + négation dans la même proposition (« no effusion », « pas
d'épanchement »). C'est une aide à la saisie : l'utilisateur coche ou décoche avant
d'enregistrer. Rien n'est ajouté automatiquement.
"""
from __future__ import annotations

import re
import unicodedata

KEYWORDS = {
    "Atelectasis": r"atelecta\w*|(?:lung|lobar) collapse",
    "Cardiomegaly": r"cardiomegal\w*|enlarged (?:heart|cardiac\w*)|coeur (?:elargi|augmente)",
    "Effusion": r"(?:pleural )?effusions?|epanchements?(?: pleura\w*)?",
    "Infiltration": r"infiltrat\w*",
    "Mass": r"mass(?:es)?|masses?",
    "Nodule": r"nodul\w*",
    "Pneumonia": r"pneumonias?|pneumonies?|pneumopathies?",
    "Pneumothorax": r"pneumothora\w*",
    "Consolidation": r"consolidat\w*|condensations?",
    "Edema": r"(?:pulmonary )?o?edema|oedemes?",
    "Emphysema": r"emphysem\w*",
    "Fibrosis": r"fibros\w*|fibrotic",
    "Pleural_Thickening": r"pleural thickening|thickened pleura|epaississements? pleura\w*",
    "Hernia": r"(?:hiat\w* )?hernias?|hernies?(?: hiatales?)?",
}
NEG = re.compile(r"\b(?:no|not|without|negative for|free of|ruled out|absence of|absent|resolved|"
                 r"pas d[e']?|sans|aucune?|absence d[e']?)\b")
END = re.compile(r"[.;:\n]|\b(?:but|however|mais|with|avec)\b")


def _norm(t: str) -> str:
    t = t.lower().replace("œ", "oe").replace("’", "'")
    return "".join(c for c in unicodedata.normalize("NFD", t) if not unicodedata.combining(c))


def suggest(text: str) -> list[str]:
    found = []
    for clause in END.split(_norm(text)):
        neg = NEG.search(clause or "")
        for name, pat in KEYWORDS.items():
            m = re.search(rf"\b(?:{pat})\b", clause or "")
            if m and not (neg and neg.start() < m.start()) \
                    and not re.search(r"\b(?:ruled out|absente?|resolved)\b", clause[m.end():]) \
                    and name not in found:
                found.append(name)
    return [k for k in KEYWORDS if k in found]
