| Modèle | Modalités | AUC macro test (moy. ± é.-t.) | AP macro test | Paramètres entraînés | Paramètres totaux | Temps / époque |
|---|---|---|---|---|---|---|
| Unimodal image | image | 0.7362 ± 0.0009 | 0.1811 ± 0.0005 | 267,022 | 7,220,878 | 0.93 s |
| Unimodal clinique | clinique | 0.6372 ± 0.0019 | 0.1093 ± 0.0006 | 24,782 | 24,782 | 0.59 s |
| Fusion tardive (moyenne) | image + clinique | 0.7368 ± 0.0017 | 0.1813 ± 0.0029 | 291,804 | 7,245,660 | 1.34 s |
| Fusion simple (concaténation) | image + clinique | 0.7392 ± 0.0020 | 0.1840 ± 0.0011 | 287,950 | 7,241,806 | 1.15 s |
| Fusion retenue (FiLM + porte) | image + clinique | 0.7352 ± 0.0035 | 0.1790 ± 0.0007 | 714,460 | 7,668,316 | 1.44 s |

| Modèle | AUC test | sans image | sans clinique |
|---|---|---|---|
| Fusion tardive (moyenne) | 0.7368 | 0.6354 | 0.7345 |
| Fusion simple (concaténation) | 0.7392 | 0.5853 | 0.7341 |
| Fusion retenue (FiLM + porte) | 0.7352 | 0.6011 | 0.7239 |

| Comparaison | Écart d'AUC (ensemble des graines) | IC 95 % bootstrap patients |
|---|---|---|
| film_gate vs image_only | -0.0014 | [-0.0041 ; +0.0015] |
| film_gate vs concat | -0.0045 | [-0.0069 ; -0.0020] |
| concat vs image_only | +0.0030 | [+0.0012 ; +0.0047] |
| late vs image_only | -0.0005 | [-0.0030 ; +0.0021] |
| film_gate vs late | -0.0009 | [-0.0037 ; +0.0019] |
