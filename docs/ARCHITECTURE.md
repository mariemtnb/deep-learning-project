# Architecture du système

```mermaid
flowchart LR
  subgraph D[Données]
    NIH[NIH ChestX-ray14<br/>112 120 radios + clinique] --> P[Pipeline DVC<br/>validation, appariement,<br/>découpage par patient]
    P --> T[(dataset.parquet)]
    P --> V[(vecteurs image<br/>encodeur affiné)]
  end
  subgraph E[Expériences]
    T & V --> O[Optuna<br/>40 essais x 5 familles]
    O --> EV[Protocole 5 graines<br/>ablations, robustesse,<br/>explicabilité]
    EV --> S[Choix du modèle<br/>export ONNX]
  end
  S --> R[(Registre MLflow<br/>alias champion / challenger)]
  subgraph P2[Production]
    R --> API[API FastAPI<br/>/predict /explain<br/>/health /metrics]
    WEB[Site web] <--> API
    API --> J[(Journal SQLite<br/>sans donnée brute)]
    J --> DR[Dérive par modalité<br/>MMD, PSI]
    API --> PR[Prometheus] --> G[Grafana]
  end
  WEB -->|radio + étiquettes| X[(Radios ajoutées)]
  X --> RT[Réentraînement]
  V --> RT
  DR -->|alerte, décision humaine| RT
  RT -->|challenger| R
```

## Composants

| Composant | Fichiers | Rôle |
|---|---|---|
| Pipeline | `dvc.yaml`, `src/ingestion` … `src/splitting` | Des CSV bruts à la table d'apprentissage, avec contrôles bloquants |
| Encodeur | `src/finetune.py` | DenseNet-121 affiné sur les radios, un par graine ; ses vecteurs sont mis en cache |
| Têtes | `src/heads.py`, `src/models` | Fusion image + clinique, entraînée sur les vecteurs en quelques secondes |
| Évaluation | `src/evaluation` | Optimisation, protocole, ablations, robustesse, explicabilité, choix |
| Paquet | `src/packaging.py`, `deploy/champion` | `encoder.onnx`, `head.onnx`, calibration, échantillon de référence, provenance |
| Registre | `src/serving/registry.py` | Versions MLflow ; l'API ne connaît que l'alias `champion` |
| API et site | `service`, `app/web` | Prédiction, explication, ajout de radios, versions, surveillance |
| Dérive | `src/serving/drift.py`, `src/drift_scenario.py` | Statistiques, seuils, scénario d'assombrissement |
| Réentraînement | `src/retrain.py` | Nouveau modèle, comparaison au champion, règles de promotion |

## Choix et compromis

**ONNX plutôt que PyTorch dans l'API.** L'image Docker n'embarque pas PyTorch, donc elle est
plus légère et démarre plus vite. Le prix : Grad-CAM n'a pas d'autograd et passe par des différences finies
sur la tête (1 024 canaux). Un test vérifie que la carte est la même qu'avec PyTorch.

**Même prétraitement à l'entraînement et en production.** `src/preprocessing/model_input.py` est
la seule fonction de préparation, importée des deux côtés. Un test vérifie l'égalité bit à bit.

**Le registre est amorcé par Git.** `deploy/champion` est versionné. Après un `git clone`, le
registre MLflow est vide : l'API y enregistre ce paquet, avec son commit et l'empreinte des
données, puis le charge par l'alias. Le modèle vient donc toujours du registre.

**Le réentraînement ne touche que la tête.** Affiner l'encodeur demande un GPU et plus d'un quart
d'heure ; la tête se réentraîne vite sur les vecteurs en cache. Limite : si les nouvelles
radios sont très différentes, il faut relancer `dvc repro finetune` à la main.

**Promotion sur décision humaine par défaut.** Un challenger est promu automatiquement seulement si
l'utilisateur le demande et si les trois règles passent (AUC globale, pire pathologie, calibration).

**Cible de déploiement : Docker Compose sur une machine locale.** Le modèle répond vite sur CPU, le trafic est
celui d'une démonstration, et des images médicales n'ont pas à quitter la machine. Un cluster
Kubernetes ajouterait du travail sans besoin. L'image publiée sur GHCR reste utilisable ailleurs.

## Sécurité

- Les ports n'écoutent que sur `127.0.0.1`. **Il n'y a pas d'authentification** : avant toute
  ouverture au réseau, il faut un proxy avec connexion et HTTPS.
- Écritures refusées si elles viennent d'un autre site ouvert dans le navigateur (contrôle `Origin`).
- Images : PNG ou JPEG réellement décodables, 25 Mo et 40 millions de pixels au plus, métadonnées
  supprimées avant stockage.
- Téléchargement de jeux de données par lien : adresses internes refusées.
- Conteneur non root (uid 10001).
