# Démonstrations

## Avant de commencer

- Fermer les autres applications, passer le navigateur en plein écran.
- Lancer `start.bat`. Le site s'ouvre sur http://localhost:8000.
- Dans un second terminal : `python scripts/mlflow_ui.py`, puis http://127.0.0.1:5000.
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

## Tâche 6, vidéo

La vidéo est `report/demo.mp4`. La voix est une voix de synthèse et le texte est aussi écrit en bas de l'écran.
Le réentraînement et la simulation de dérive sont accélérés. Texte de la vidéo, à utiliser aussi pour refaire la
démonstration en direct :

1. Bonjour. Voici le projet de deep learning de Abir Mhamdi, Mariem Tanabene et Nouhe Laaroussi.
2. Notre site reçoit une radio du thorax et quelques informations sur le patient. Il donne la probabilité de 14 maladies.
3. Nous choisissons une radio du test. L'âge, le sexe, la vue et le suivi sont remplis automatiquement.
4. Le modèle trouve bien Effusion. Les barres orange montrent les maladies qui dépassent le seuil d'alerte.
5. La zone rouge montre où le modèle a regardé. Plus bas, on voit que la décision vient surtout de l'image.
6. Le modèle se trompe aussi. Ici, la radio montre une cardiomégalie, et il ne la trouve pas.
7. Ce site est un projet d'étudiants. Il ne faut pas l'utiliser pour un vrai diagnostic.
8. Le site utilise notre API. On peut aussi l'appeler depuis un autre programme.
9. Sur cette page, on peut ajouter une radio et écrire sa description.
10. Le site propose les maladies à partir du texte. Il faut toujours les vérifier avant d'enregistrer.
11. La radio est ajoutée aux données d'entraînement. La validation et le test ne changent pas.
12. Nous lançons maintenant le réentraînement. Cette partie de la vidéo est accélérée.
13. Le nouveau modèle est comparé à l'ancien avec trois règles. Ensuite, c'est l'utilisateur qui choisit la version à utiliser.
14. Ici, nous simulons un appareil mal réglé. Les radios deviennent de plus en plus sombres.
15. L'alerte arrive à la fenêtre 7, quand il reste 70 % de la luminosité. Il n'y a pas de fausse alerte avant.
16. La page Datasets permet d'ajouter un jeu de données et de changer sa description.
17. Voici les résultats sur le test. L'image seule et la concaténation ont presque le même score, environ 0,81.
18. MLflow garde tous nos essais, avec leurs réglages et leurs scores.
19. Avec Docker, Prometheus et Grafana suivent les requêtes et le temps de réponse. Cette image vient d'un test précédent.
20. À chaque changement, GitHub lance les tests. Pour une nouvelle version, il publie aussi l'image Docker.
21. Dans notre projet, les données cliniques n'ont pas amélioré le modèle. Ce qui a aidé, c'est d'affiner l'encodeur sur les radios. Merci.

Après une démonstration en direct : supprimer la radio ajoutée sur la page *Training X-rays* et garder la version 1
du modèle, pour que le site corresponde au rapport.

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
