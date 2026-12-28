# Risques et données personnelles

## 1. Usage prévu

Outil pédagogique : montrer un système multimodal complet sur des données publiques. **Ce n'est pas
un dispositif médical.** Il n'a été validé par aucun médecin, dans aucun hôpital.

## 2. Analyse de risques

| Risque | Conséquence | Gravité | Ce que nous faisons | Ce qui reste |
|---|---|---|---|---|
| Pathologie manquée (faux négatif) | Retard de prise en charge | Élevée | Seuils par pathologie, sensibilité affichée avec chaque explication, avertissement permanent | Les étiquettes NIH sont elles-mêmes bruitées |
| Fausse alerte | Examens inutiles, inquiétude | Moyenne | Probabilités calibrées, spécificité affichée | Les pathologies rares donnent surtout de fausses alertes |
| Utilisation pour un vrai diagnostic | Décision sur un modèle non validé | Élevée | Mention sur la page de prédiction et dans la fiche du modèle | Un avertissement n'empêche pas l'usage |
| Image hors domaine (photo, enfant, autre appareil) | Réponse sans valeur mais assurée | Élevée | Distance à la référence et test de couleur, message « ne pas se fier » | Le détecteur laisse passer des images proches |
| Raccourci : la vue AP signale un patient alité | Le modèle apprend la gravité, pas la lésion | Moyenne | Shapley par modalité, test avec vue inversée, sous-groupes AP/PA | L'encodeur image voit aussi la vue |
| Performances inégales selon sexe ou âge | Soins inégaux | Élevée | AUC par sous-groupe dans le rapport | Un seul hôpital américain, très peu d'enfants |
| Carte de chaleur prise pour une localisation | Fausse confiance | Moyenne | Comparaison aux boîtes de radiologues publiée | La carte fait 7 × 7 cases |
| Radio mal étiquetée ajoutée au réentraînement | Modèle dégradé | Moyenne | Comparaison au champion, promotion manuelle, retour arrière | Un empoisonnement lent passerait sous les seuils |
| Dérive silencieuse | Baisse de qualité invisible | Moyenne | MMD, PSI, alertes | La dérive des entrées ne mesure pas la performance |

## 3. Données personnelles

Les données de santé sont sensibles, au sens de la loi organique tunisienne n° 2004-63 du 27 juillet
2004 comme du RGPD (article 9). Les données d'entraînement (NIH) sont publiques et
dé-identifiées. Le risque porte sur les radios envoyées au site.

| Principe | Mise en œuvre |
|---|---|
| Minimisation | Une prédiction n'enregistre ni l'image, ni le nom du fichier, ni l'âge exact (tranche d'âge seulement) |
| Ce qui est gardé | Projection réduite du vecteur image, tranches cliniques, probabilités, latence, pour calculer la dérive |
| Conservation limitée | Journal effacé après 90 jours (`deployment.log_retention_days`) |
| Finalité et choix | Une radio n'entre dans l'entraînement que si l'utilisateur l'ajoute lui-même sur la page dédiée |
| Droit à l'effacement | Bouton « Delete » : l'image et sa ligne sont supprimées |
| Localisation | Tout reste sur la machine ; aucun appel à un service externe |

**Limites à connaître.** Le texte brûlé dans l'image (nom du patient) n'est pas détecté : il faut
le masquer avant l'ajout. Supprimer une radio ne retire pas son influence d'un modèle déjà entraîné :
il faut réentraîner. Une projection de vecteur n'est pas une anonymisation prouvée.

**Avant un usage réel**, il faudrait notamment étudier les formalités auprès de l'INPDP (déclaration,
autorisation pour les données de santé), une analyse d'impact au sens de l'article 35 du RGPD, une
base légale ou un consentement, et le statut de dispositif médical. Ce document ne vaut pas avis juridique.
