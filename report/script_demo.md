# Démonstrations

## Avant de commencer

- Fermer les autres applications, passer le navigateur en plein écran.
- Lancer `start.bat`. Le site s'ouvre sur http://localhost:8000.
- Dans un second terminal : `mlflow ui --backend-store-uri sqlite:///mlflow.db`, puis http://127.0.0.1:5000.
- MLflow et le réentraînement utilisent les fichiers locaux : faire la démonstration sur le PC du projet.

## Tâche 5 (environ 7 minutes)

| Temps | À l'écran | À dire |
|---|---|---|
| 0:00 | MLflow, liste des expériences, étude Optuna de `concat` | 40 essais par famille, le même budget pour toutes. L'objectif est l'AUC de validation. |
| 1:30 | Sélectionner plusieurs essais, « Compare » | Les essais avec l'encodeur figé restent vers 0,78, ceux avec l'encodeur affiné vers 0,84. |
| 2:30 | Site, page *Final evaluation*, comparaison des modèles | Aucune fusion ne bat l'image seule : l'intervalle de la concaténation contient zéro. |
| 3:30 | Page *Predict*, exemple Effusion, cliquer *Predict* | La carte montre la zone, les barres montrent la part de l'image et de la clinique. |
| 4:30 | Changer l'âge et la vue, relancer | Le résultat bouge à peine : le modèle suit l'image. |
| 5:30 | Page *Final evaluation*, robustesse | Sans image, l'AUC tombe à 0,52. Un bruit presque invisible la fait passer de 0,81 à 0,67. |
| 6:30 | Même page, choix du modèle | Concaténation : à égalité avec la meilleure, plus robuste que FiLM, quatre fois moins de paramètres. |

## Tâche 6, vidéo (environ 6 minutes)

| Temps | À l'écran | À dire |
|---|---|---|
| 0:00 | Page *Predict*, une radio, le résultat | Ce que fait le système. Usage pédagogique, pas de diagnostic réel. |
| 1:00 | Même page, exemple Cardiomegaly | Le modèle se trompe ici. On le montre plutôt que de le cacher. |
| 1:40 | http://localhost:8000/docs, `POST /predict` | Le site utilise la même API que n'importe quel client. |
| 2:10 | Page *Training X-rays*, ajouter une radio, sa description, ses étiquettes | La radio va dans l'entraînement seulement ; la validation et le test ne changent pas. |
| 3:00 | Lancer le réentraînement, attendre la comparaison (moins d'une minute) | Trois règles comparent le nouveau modèle à l'actuel. Une personne décide. |
| 4:00 | Page *Monitoring*, lancer la simulation de dérive | L'alerte arrive à la fenêtre 7, avant que les prédictions ne bougent. |
| 4:50 | `docker compose up -d`, puis Grafana sur http://localhost:3000 | Cinq services, le même modèle, les métriques en direct. |
| 5:30 | GitHub, onglet *Actions* | Les tests passent avant la construction et la publication de l'image. |

Après la vidéo : supprimer la radio ajoutée sur la page *Training X-rays*. Ne pas promouvoir le nouveau modèle,
ou revenir à la version 1, pour que le site corresponde au rapport.

Si une étape échoue pendant la soutenance, passer à la vidéo et continuer à commenter.

## Questions probables

- **Pourquoi garder la fusion si elle n'aide pas ?** Elle ne coûte rien, accepte l'absence de clinique et
  pourra recevoir des variables plus utiles. Ce n'est pas un gain de performance.
- **Pourquoi FiLM n'a pas marché ?** La radio contient déjà la vue, le sexe et une bonne partie de l'âge. FiLM n'agit
  aussi qu'en fin de réseau, sur un encodeur entraîné sans la clinique.
- **Pourquoi 0,84 en validation et 0,81 au test ?** Les patients du test sont plus malades et plus suivis.
- **Pourquoi Wilcoxon n'est jamais significatif ?** Avec 5 graines, sa plus petite valeur p est 0,0625.
- **Le réentraînement corrige-t-il la dérive ?** Non, pas celle-ci : il ne touche pas l'encodeur.
- **Que devient une radio envoyée ?** Une prédiction ne l'enregistre pas. Seul un ajout explicite la garde, et un
  bouton l'efface.
