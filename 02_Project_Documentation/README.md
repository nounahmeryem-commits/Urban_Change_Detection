# 02 — Project Documentation

**Urban Change Detection using Deep Learning and Multitemporal Remote Sensing Images**

UrbanVision AI est un projet académique de détection automatique des changements de bâtiments à partir d'images multitemporelles, réalisé en équipe de quatre membres (BDIA, ENSA Tétouan).

## Navigation

- [Méthodologie](methodology.md)
- [Pipeline et reproductibilité](project_pipeline.md)
- [Schéma modifiable dans Draw.io](architecture.drawio)
- [Données et sources](../01_Dataset/README.md)

## Architecture générale

![Pipeline UrbanVision AI : données, préparation par modèle, quatre méthodes de détection, analyse NLCD indépendante et application envisagée](architecture.png)

- **PNG** : version haute résolution pour l'affichage sur GitHub et le rapport.
- **Draw.io** : [architecture.drawio](architecture.drawio), source modifiable du même schéma. Télécharger le fichier puis l'ouvrir dans [diagrams.net](https://app.diagrams.net/).

Les blocs Exploration et Préparation décrivent des étapes logiques communes ; les implémentations de prétraitement restent propres aux modules des modèles. Les flèches en pointillés indiquent des intégrations envisagées pour l'application, non une validation de leur fonctionnement.

## Modules du dépôt

| Module | Rôle |
|---|---|
| 01_Dataset | Documentation des données |
| 02_Project_Documentation | Documentation et architecture |
| [03_Baseline](https://github.com/nounahmeryem-commits/Urban_Change_Detection/tree/main/03_Baseline) | Références classiques et Gradient Boosting |
| [04_Siamese_CNN](https://github.com/nounahmeryem-commits/Urban_Change_Detection/tree/main/04_Siamese_CNN/04_Siamese_CNN) | CNN siamois, préparation, entraînement et évaluation |
| [05_Siamese_UNet](https://github.com/nounahmeryem-commits/Urban_Change_Detection/tree/main/05_Siamese_UNet) | Architecture et entraînement original du Siamese U-Net (membre 3) |
| [06_Loss_Experiments](https://github.com/nounahmeryem-commits/Urban_Change_Detection/tree/main/06_Loss_Experiments) | Comparaison des fonctions de perte V1/V2 et copies des dépendances V2 (membre 4) |
| [07_NLCD_Analysis](https://github.com/nounahmeryem-commits/Urban_Change_Detection/tree/main/07_NLCD_Analysis) | Analyse territoriale indépendante |
| [08_Results](https://github.com/nounahmeryem-commits/Urban_Change_Detection/tree/main/08_Results) | Synthèse et métriques comparatives |
| 09_Application | Interface interactive envisagée, non présente sur main lors de la consultation |


## Provenance

- [Dépôt public GitHub, branche main](https://github.com/nounahmeryem-commits/Urban_Change_Detection/tree/66b521cba3bc680c59205462ab2b411d79f9cb78), consulté le 28/12/2026 (commit de tête observé : `66b521c`).
- Plan_Travail_Urban_Change_Detection(2).pdf : organisation initiale et responsabilités.
- Urban_Change_Detection_GitHub(2).zip : notebook Baseline et résultats exportés le 26/12/2026.
- Rapport_Baseline_UrbanVision_AI_Insaf_Fergani.pdf : protocole et limites de la Baseline.
