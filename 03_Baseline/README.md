# Baseline : détection de changements urbains

Partie du membre 1 (Insaf Fergani) du projet **Urban Change Detection**. L'objectif est de détecter les nouveaux bâtiments à partir de deux images d'une même zone (avant et après) et de fournir une référence pour les modèles Siamese CNN et Siamese U-Net.

## Fichiers

| Fichier | Contenu |
|---|---|
| [01_Baseline_Urban_Change_Detection.ipynb](01_Baseline_Urban_Change_Detection.ipynb) | Prétraitement, expérimentations, validation, test et visualisations |
| [baseline.py](03_Baseline/baseline.py) | Fonctions des méthodes classiques |
| [baseline_results.csv](03_Baseline/baseline_results.csv) | Recherche des paramètres sur validation |
| [comparison_six_methods.csv](03_Baseline/comparison_six_methods.csv) | Comparaison des six méthodes sur LEVIR-CD |
| [best_baseline.json](03_Baseline/best_baseline.json) et [inference_config.json](03_Baseline/inference_config.json) | Paramètres retenus pour la prédiction |
| [feature_boosting/](03_Baseline/feature_boosting/) | Modèle de Gradient Boosting et artefacts associés |
| [generalization_comparison.csv](03_Baseline/generalization_comparison.csv) | Tests externes NAIP et WHU-CD |
| [nlcd_proportions.csv](03_Baseline/nlcd_proportions.csv) | Analyse géographique de l'occupation du sol |
| [08_Results/predictions/baseline/](08_Results/predictions/baseline/) | Prédictions exportées |
| [Baseline_UrbanVision.pdf](Baseline_UrbanVision.pdf) | Rapport synthétique |

## Méthodes

- **Original** : différence absolue des pixels RGB et seuil fixe (50).
- **Optimized** : seuil optimisé sur validation (105).
- **Improved** : histogram matching, flou gaussien et morphologie (seuil 75, noyau 3).
- **Illumination** : normalisation de la luminance LAB (seuil 93).
- **Combined** : normalisation LAB et morphologie (seuil 55, noyau 5).
- **Gradient Boosting** : 35 caractéristiques multi-échelles, modèle supervisé, seuil 0,70 et noyau 5.

Les cinq premières méthodes fonctionnent sans entraînement. Gradient Boosting est du Machine Learning classique, pas du Deep Learning.

## Installation

```bash
pip install numpy opencv-python scikit-image scikit-learn pandas matplotlib rasterio pyproj joblib
```

Pour reproduire l'environnement, consulter [versions.json](03_Baseline/versions.json) et les éventuelles dépendances supplémentaires du notebook.

## Utilisation

Ouvrir le notebook principal dans Jupyter ou Kaggle. Configurer les chemins d'accès à LEVIR-CD (dossiers `train/`, `val/`, `test/`, chacun avec `A/`, `B/`, `label/`) et aux données complémentaires selon les cellules du notebook. Exécuter les cellules dans l'ordre.

## Validation et entraînement

LEVIR-CD : 445 / 64 / 128 paires de 1024 × 1024. Les seuils et noyaux sont choisis sur validation. Gradient Boosting utilise 120 paires d'entraînement et 120 000 échantillons de 35 caractéristiques, avec rééquilibrage des classes. Le F1 de validation atteint 0,322 pour Gradient Boosting et 0,173 pour Combined.

## Résultats

| Méthode (test LEVIR-CD) | Précision | Rappel | F1 | IoU |
|---|---:|---:|---:|---:|
| Original | 0,062 | 0,455 | 0,109 | 0,058 |
| Optimized | 0,107 | 0,164 | 0,130 | 0,069 |
| Improved | 0,127 | 0,220 | 0,161 | 0,088 |
| Illumination | 0,112 | 0,203 | 0,144 | 0,078 |
| Combined | 0,141 | 0,207 | 0,167 | 0,091 |
| Gradient Boosting | **0,230** | **0,575** | **0,328** | **0,196** |

Accuracy sur le test : 88,02 % pour Gradient Boosting, contre 89,53 % pour Combined et 94,91 % pour une prédiction toujours négative. Le F1 est privilégié en raison du déséquilibre des classes (5,09 % de pixels changés).

### Tests sur d'autres sources (sans réentraînement)

| Jeu | F1 Combined | F1 Gradient Boosting |
|---|---:|---:|
| NAIP original | 0,073 | 0,195 |
| NAIP harmonisé | 0,071 | 0,115 |
| WHU-CD original | 0,248 | 0,427 |
| WHU-CD harmonisé | 0,257 | 0,390 |

- NAIP : trois paires de tuiles de 2018/2022, évaluées à 512 × 512.
- WHU-CD : images 2012/2016, ramenées à environ 0,5 m et traitées par tuiles 512 × 512.
- NLCD : analyse des classes aménagées 21 à 24 de 2002 à 2018, après prédiction.

## Limites

- Faux positifs dus notamment à l'éclairage, à la végétation et aux textures.
- F1 encore modeste sur LEVIR-CD ; le test a été inspecté pendant le développement.
- Généralisation limitée, notamment sur NAIP (trois tuiles, annotations potentiellement incomplètes).
- Résolution NLCD de 30 m : analyse géographique indicative.

## Non inclus dans le dépôt

Les datasets bruts et les éventuelles clés d'accès aux données. Les fichiers de résultats et les configurations permettent de consulter les expériences déjà réalisées.
