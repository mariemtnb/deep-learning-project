# Diagnostic assisté sur radiographie thoracique : système multimodal de bout en bout

Module Deep Learning, Tâches 3 à 6. Équipe : Abir Mhamdi, Mariem Tanabene, Nouhe Laaroussi.
Entrée multimodale : une radiographie thoracique (NIH ChestX-ray14) et les données cliniques
associées (âge, sexe, vue AP/PA, numéro de suivi). Sortie visée : 14 pathologies, multi-label.

Ce dépôt contient :

- un pipeline de données automatisé (`dvc repro`), configuré par `configs/params.yaml`,
  avec des contrôles qualité qui l'arrêtent en cas de problème ;
- l'entraînement et l'évaluation de cinq modèles (image seule, clinique seule, fusion
  tardive, concaténation, FiLM + porte), intégrés au pipeline et suivis dans MLflow ;
- l'optimisation, l'évaluation approfondie et le choix du modèle final (Tâche 5) ;
- une API, un site web, la surveillance et une boucle de réentraînement (Tâche 6) ;
- des tests (données, chargement, modèles, API) et une CI GitHub Actions qui exécute tout, y
  compris un entraînement de fumée, sur un échantillon ;
- les rapports : `report/rapport_tache3.pdf` (DataOps, choix de la fusion) et
  `report/rapport_tache4.pdf` (implémentation, entraînement, résultats),
  `report/rapport_tache5.pdf` (optimisation, évaluation) et `report/rapport_final.pdf`.

## Lancer le site

**Windows :** double-cliquez sur `start.bat`. Il installe ce qui manque au premier lancement, démarre
le serveur et ouvre <http://localhost:8000>. Ailleurs : `python app/run.py`.

| Page | Ce qu'on y fait |
|---|---|
| Predict | Envoyer une radio et/ou les données cliniques, voir les probabilités et l'explication |
| Training X-rays | Ajouter des radios décrites et étiquetées, réentraîner, comparer, changer de version |
| Monitoring | Trafic, latence, dérive, simulation d'une panne d'appareil |
| Datasets | Ajouter un jeu de données, le décrire, le nettoyer, le télécharger |
| Final evaluation, First models, Data report | Résultats des Tâches 5, 4 et 3 |

La prédiction marche juste après un `git clone`. **Réentraîner** demande en plus les vecteurs
d'entraînement : `dvc pull` (voir « Récupérer les données »).

Outil pédagogique, pas un dispositif médical : voir `docs/RESPONSIBLE_AI.md`.

## Installation

Python 3.11 à 3.13.

```bash
python -m venv .venv
.venv\Scripts\activate          # Windows ; sous Linux/macOS : source .venv/bin/activate
pip install -r requirements.txt
# apprentissage : PyTorch (GPU CUDA 13 ou CPU), puis MLflow et matplotlib
pip install torch==2.14.1 torchvision --index-url https://download.pytorch.org/whl/cu130   # ou .../whl/cpu
pip install -r requirements-dl.txt
```

## Essayer tout de suite (sans télécharger les 45 Go)

Un échantillon de 40 patients (112 radiographies réduites à 128×128) est versionné dans
`data/sample/`. C'est lui qu'utilise la CI.

```bash
python -m src.cli all --config configs/sample.yaml   # pipeline complet, ~3 s
python -m pytest                                               # 65 tests
python scripts/demo_quality_failure.py --fault leak  # échec contrôlé d'un test qualité
```

Résultats dans `build/sample/` (rapport qualité HTML, statistiques, logs JSON).

## Récupérer les données

Trois niveaux, selon ce dont vous avez besoin.

**1. Données préparées (DVC).** Les métadonnées brutes et les tables produites sont
versionnées avec DVC. Le stockage distant `shared` est un dossier partagé (dossier Google
Drive synchronisé par Drive pour ordinateur). Une fois l'accès au dossier obtenu :

```bash
dvc remote modify --local shared url "G:/Mon Drive/dvc-deep-learning"   # votre chemin
dvc pull
```

`--local` écrit dans `.dvc/config.local`, qui n'est pas versionné : chacun garde son chemin.

**2. Images (Kaggle).** Les images ne sont pas dans DVC (45 Go, immuables, déjà
hébergées). Téléchargez depuis Kaggle :

- NIH : <https://www.kaggle.com/datasets/nih-chest-xrays/data>
- Pneumonia : <https://www.kaggle.com/datasets/paultimothymooney/chest-xray-pneumonia>

Décompressez dans `project deep learning datasets/` à la racine du dépôt (ou changez
`paths.nih_images` et `paths.pneumonia_images` dans `configs/params.yaml`) :

```
project deep learning datasets/
├── NIH Chest X-rays/images_001 ... images_012/images/*.png
└── Chest X-Ray Images (Pneumonia)/chest_xray/chest_xray/{train,val,test}/{NORMAL,PNEUMONIA}
```

**3. Métadonnées seules.** Si vous n'avez pas accès au stockage DVC, copiez
`Data_Entry_2017.csv`, `BBox_List_2017.csv`, `test_list.txt` et `train_val_list.txt`
du téléchargement NIH dans `data/raw/nih/`.

## Exécuter le pipeline

```bash
dvc repro          # reconstruit ce qui a changé, dans l'ordre des dépendances
dvc dag            # graphe des étapes
dvc metrics show   # analyse des modalités et dérive
```

Sans DVC, la même chose étape par étape :

```bash
python -m src.cli all                   # tout
python -m src.cli validate              # une seule étape
```

> Sous Windows avec Python 3.13, si `dvc` plante sans message (code 139), utilisez
> `python scripts/dvc_safe.py repro` : c'est un contournement d'un plantage de `logging`
> propre à certaines installations de Python, pas un problème du projet.

| Étape | Rôle | Sortie principale |
|---|---|---|
| `ingest` | lecture des CSV NIH, renommage des colonnes | `data/interim/metadata_raw.parquet` |
| `index_images` | inventaire des 112 120 images, contrôle taille/mode sur 300 | `data/interim/image_index.parquet` |
| `validate_raw` | schémas pandera, manquants, doublons, âges, couverture image ↔ CSV | `reports/validation_raw.json` |
| `preprocess` | réparation des âges, labels multi-hot, variables dérivées | `data/interim/metadata_clean.parquet` |
| `align` | appariement image ↔ clinique, masque de modalités | `data/interim/aligned.parquet` |
| `split` | train/val/test par patient | `data/processed/dataset.parquet` |
| `validate` | fuite de patients, cohérence des labels et des modalités | `reports/validation_processed.json` |
| `analyze` | apport de la clinique seule, prévalence par vue | `reports/modality_analysis.json` |
| `report` | statistiques et rapport qualité HTML | `outputs/summary.json`, `reports/quality_report.html` |
| `examples`, `dashboard` | tableau de bord du projet | `outputs/dashboard.html` |
| `drift` | dérive par rapport à la version de référence (PSI) | `reports/drift.json` |

Chaque étape écrit aussi `reports/stages/<etape>.json` (volumes, durée, empreintes MD5
des entrées et sorties, commit) et ajoute ses événements à `logs/pipeline.jsonl`.

## Arborescence

```
configs/            params.yaml (complet), sample.yaml (CI)
data/raw/nih.dvc    métadonnées NIH suivies par DVC
data/sample/        échantillon versionné dans Git
src/
  ingestion/        une source par module (métadonnées, images)
  validation/       schémas pandera et contrôles qualité
  preprocessing/    nettoyage, variables
  alignment/        appariement image ↔ clinique
  splitting/        découpage par patient
  analysis/         mesures pour le choix de fusion
  reporting/        statistiques, rapport qualité, tableau de bord
  monitoring/       dérive entre versions
  data/             Dataset multimodal, collate, augmentations
  models/           encoders/, fusion/ (single, late, concat, film_gate), multimodal.py
  features.py       cache des représentations image
  train.py, evaluate.py, compare.py, mlops.py
tests/              tests unitaires, de données et du prototype
docs/DATA_CARD.md   fiche de données
report/             rapport PDF et sa source
  evaluation/       Tâche 5 ; serving/, retrain.py, drift_scenario.py : Tâche 6
service/            API FastAPI
app/                site web (React), run.py
deploy/             modèle versionné, Prometheus, Grafana, nginx
dvc.yaml, dvc.lock  définition et état du pipeline
```

## Entraînement et suivi des expériences (Tâche 4)

Une seule commande entraîne et évalue les cinq modèles (3 graines chacun) à partir des
données versionnées, puis produit le tableau comparatif :

```bash
dvc repro compare            # features -> train@* -> evaluate@* -> compare
dvc metrics show             # AUC / AP de test par modèle
dvc plots show               # courbes d'apprentissage, AUC par classe
```

Un seul modèle, ou une variante sans toucher au fichier :

```bash
dvc repro train@film_gate evaluate@film_gate
dvc exp run -S "train.lr=0.0005" -S "model.dim=128"
python -m src.train --exp concat --seeds 0 --epochs 5      # hors DVC
```

| Étape | Rôle | Sortie |
|---|---|---|
| `features` | DenseNet-121 ImageNet figé, vecteur 1024 par image + une vue augmentée par image de train | `data/features/` (DVC) |
| `train@<exp>` | entraîne l'expérience pour chaque graine, sélection sur l'AUC de validation, arrêt anticipé | `models/<exp>/seed*.pt` |
| `evaluate@<exp>` | test (une fois par modèle final), modalité masquée, graphiques | `reports/eval/<exp>.json`, `reports/plots/<exp>/` |
| `compare` | tableau comparatif, IC bootstrap par patient | `reports/results.md`, `reports/metrics.json` |
| `results_page` | page « Model results » de l'interface (graphiques, IC, courbes) | `outputs/results.html` |

Les expériences sont décrites dans `configs/params.yaml` (sections `model`,
`experiments`, `train`) : changer d'encodeur ou de fusion se fait dans la configuration
(`src/models/multimodal.py` assemble encodeurs, fusion et tête).

**Consulter les expériences :**

```bash
mlflow ui --backend-store-uri sqlite:///mlflow.db     # http://127.0.0.1:5000
```

Chaque exécution (une par modèle et par graine) contient la configuration complète,
les tags `model_type`, `author`, `git_commit`, `dvc_lock_md5`, `data_md5`, les courbes
par époque (pertes, AUC de validation, temps, mémoire, moyenne de la porte), les
métriques de test, le meilleur modèle et les graphiques.

## Optimisation et évaluation (Tâche 5)

```bash
dvc repro select             # cache d'images -> affinage -> Optuna -> protocole -> ... -> choix
dvc repro optimize           # recherche d'hyperparamètres seule
```

| Étape | Rôle | Sortie |
|---|---|---|
| `image_cache` | 112 120 images en 224 × 224 (5,6 Go, local) | `data/cache/` |
| `finetune@<graine>` | affine DenseNet-121, puis calcule ses vecteurs | `models/encoder_ft/`, `data/features_ft/` |
| `optimize` | Optuna TPE + élagage, même budget pour les 5 familles | `reports/t5/search.json` |
| `protocol` | 5 graines, IC par patient, McNemar, Wilcoxon, calibration, sous-groupes | `reports/t5/protocol.json` |
| `ablation`, `robustness`, `explain` | un composant en moins, données dégradées, explications | `reports/t5/*.json` |
| `select` | critères fixés d'avance, export ONNX, registre | `deploy/champion/` |

## API

```bash
curl -F image=@radio.png -F age=56 -F sex=F -F view=AP http://localhost:8000/predict
curl -F age=56 -F sex=F -F view=AP http://localhost:8000/predict      # sans image
```

`POST /predict`, `POST /explain`, `GET /health`, `/model-info`, `/model-card`, `/metrics`.
Documentation interactive : <http://localhost:8000/docs>. Front : `npm ci && npm run build` dans `app/web`.

## Docker

```bash
docker compose up -d                       # site 8000, MLflow 5000, Prometheus 9090, Grafana 3000
docker compose --profile train up -d       # + conteneur de réentraînement
python scripts/smoke_api.py                # test de l'API déployée
docker build -f Dockerfile.pipeline -t chest-xray-pipeline . && docker run --rm chest-xray-pipeline
```

## Documentation

Rapports : `report/rapport_tache5.pdf`, `report/rapport_final.pdf`. Soutenance :
`report/soutenance.pptx` (notes de l'orateur incluses) et `report/script_demo.md`.
Pour les reconstruire : `python report/compose.py`, `python report/build_report.py`,
`python report/soutenance.py`. La répartition du travail se remplit dans `report/meta.yaml`.

`docs/ARCHITECTURE.md`, `docs/MODEL_CARD.md`, `docs/DATA_CARD.md`, `docs/RESPONSIBLE_AI.md`.

## Démonstration (5 à 10 min)

1. `dvc repro` : tout est à jour, rien n'est relancé. Modifier `split.val_fraction`
   dans `configs/params.yaml`, relancer : seules `split` et les étapes en aval tournent.
2. `python scripts/demo_quality_failure.py --fault leak` : un patient se retrouve dans
   deux ensembles, l'étape `validate` échoue et le pipeline s'arrête (code 1). Variantes :
   `--fault missing-image`, `--fault bad-values`.
3. Ouvrir `reports/quality_report.html`, puis présenter l'architecture (rapport, section 5).

**Tâche 4 :**

1. `dvc repro train@film_gate` après une modification de `train.lr` : seules les étapes
   de ce modèle tournent.
2. `mlflow ui --backend-store-uri sqlite:///mlflow.db` : sélectionner les exécutions et
   « Compare » (courbes d'AUC de validation, tags, paramètres).
3. `pytest tests/test_models.py -v -k "overfits or missing or reproducible"`.

**Tâches 5 et 6 :** le déroulé minuté est dans `report/script_demo.md`.
