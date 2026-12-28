# Fiche du modèle (model card)

Modèle `chest-xray-fusion`, version 1 du registre MLflow (alias `champion`).

## 1. Description

| | |
|---|---|
| Tâche | 14 pathologies thoraciques, plusieurs possibles par radio (classification multi-label) |
| Entrées | Radio de face (PNG ou JPEG) ; en option : âge, sexe, vue PA/AP, nombre de radios antérieures |
| Sorties | Une probabilité calibrée et un seuil d'alerte par pathologie, avertissements, explication |
| Architecture | DenseNet-121 affiné sur les radios, petit réseau clinique (32 neurones), concaténation, tête de 153 724 paramètres |
| Entraînement | 77 724 radios de 25 208 patients NIH ; graine 2 ; hyperparamètres choisis par Optuna (40 essais) sur la validation |
| Format | ONNX, 27,5 Mo ; environ 13 ms par radio en médiane sur processeur, 35 ms au 95e centile |
| Traçabilité | Code `14d6f89`, données DVC `d58e942c`, inscrits dans `meta.json` et dans le registre |
| Auteurs | Abir Mhamdi, Mariem Tanabene, Nouhe Laaroussi, Université SESAME, 2026 |

## 2. Usage

**Prévu :** démonstration et enseignement, sur des radios publiques ou dé-identifiées d'adultes.

**Exclu :** tout diagnostic réel, le tri de patients, les radios de profil, les enfants, les autres
examens (scanner, IRM). Aucun médecin n'a validé ce modèle.

**La radio est obligatoire pour conclure.** Sans elle, l'AUC tombe à 0,52, soit presque le hasard :
l'API répond `Undetermined` et ne lève aucune alerte.

## 3. Performances

Test officiel NIH : 25 596 radios de 2 797 patients jamais vus à l'entraînement.

- **AUC macro : 0,810** pour la version déployée ; 0,811 ± 0,003 sur 5 graines.
- Erreur de calibration (ECE) : 0,011, contre 0,098 avant calibration (moyenne de 5 graines).

| Pathologie | AUC (test) | Fréquence (val.) | Seuil d'alerte | Sensibilité (val.) | Spécificité (val.) |
|---|---|---|---|---|---|
| Atelectasis | 0,771 | 10,6 % | 22 % | 56 % | 88 % |
| Cardiomegaly | 0,886 | 2,1 % | 15 % | 41 % | 98 % |
| Effusion | 0,827 | 11,1 % | 30 % | 65 % | 92 % |
| Infiltration | 0,703 | 16,8 % | 20 % | 53 % | 78 % |
| Mass | 0,823 | 3,9 % | 24 % | 34 % | 98 % |
| Nodule | 0,756 | 5,8 % | 16 % | 34 % | 95 % |
| Pneumonia | 0,710 | 1,2 % | 5 % | 20 % | 97 % |
| Pneumothorax | 0,866 | 3,0 % | 12 % | 45 % | 96 % |
| Consolidation | 0,743 | 3,5 % | 13 % | 26 % | 96 % |
| Edema | 0,842 | 1,5 % | 13 % | 36 % | 98 % |
| Emphysema | 0,917 | 1,5 % | 16 % | 40 % | 99 % |
| Fibrosis | 0,814 | 1,5 % | 8 % | 31 % | 98 % |
| Pleural_Thickening | 0,773 | 2,7 % | 7 % | 43 % | 92 % |
| Hernia | 0,911 | 0,2 % | 24 % | 71 % | 100 % |

La sensibilité est faible pour plusieurs pathologies : **l'absence d'alerte ne veut pas dire que la
radio est normale.**

## 4. Équité et sous-groupes

AUC de la concaténation (moyenne des 5 graines) :

| Groupe | AUC | Groupe | AUC |
|---|---|---|---|
| Femmes | 0,823 | Hommes | 0,820 |
| Moins de 30 ans | 0,778 | 30 à 60 ans | 0,824 |
| 60 ans et plus | 0,812 | Vue PA / vue AP | 0,823 / 0,792 |
| Première radio | 0,871 | Dixième suivi et plus | 0,794 |

Le modèle est moins bon chez les moins de 30 ans, sur les clichés AP et chez les patients très suivis.

## 5. Limites connues

- **Les données cliniques n'apportent rien de mesurable.** L'écart avec l'image seule est de -0,0004
  (IC 95 % : -0,0018 à +0,0009). Remplacer les données cliniques par celles d'un autre patient ne
  change pas l'AUC.
- **Sensible à la qualité de l'image.** Un bruit léger (σ = 0,03) fait passer l'AUC de 0,81 à 0,67 ;
  le flou et la compression JPEG la dégradent aussi. La luminosité a peu d'effet.
- **Étiquettes avec des erreurs**, extraites automatiquement des comptes rendus, y compris dans le test.
- **Un seul hôpital** américain. Sur 624 radios pédiatriques d'un autre hôpital, l'AUC de Pneumonia est de 0,66.
- **La carte de chaleur est grossière.** Son maximum tombe dans la boîte du radiologue 34 fois sur 100
  (hasard : 8 sur 100). Elle montre une zone d'influence, pas une lésion.

## 6. Maintenance

La page Monitoring suit la dérive de l'image, des données cliniques et des prédictions. Un nouveau
modèle remplace l'actuel seulement s'il ne perd pas plus de 0,002 d'AUC, pas plus de 0,03 sur une
pathologie et pas plus de 0,01 de calibration. Voir `docs/ARCHITECTURE.md` et `docs/RESPONSIBLE_AI.md`.
