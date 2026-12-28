# 01 — Dataset

Le projet **Urban Change Detection / UrbanVision AI** détecte les changements de bâtiments à partir de deux acquisitions aériennes ou satellitaires d'une même zone.

## Jeu principal : LEVIR-CD

- Référence : Chen, H. et Shi, Z. (2020), *A Spatial-Temporal Attention-Based Method and a New Dataset for Remote Sensing Image Change Detection*, Remote Sensing, 12(10), 1662.
- [Page officielle du dataset](https://justchenhao.github.io/LEVIR/) · [Article scientifique](https://doi.org/10.3390/rs12101662).
- 637 paires RGB de 1024 × 1024 pixels, réparties en 445 train, 64 validation et 128 test. Chaque paire possède un masque de référence.
- Dans le notebook Baseline, la copie utilisée est configurée sous Kaggle dans `/kaggle/input/datasets/mdrifaturrahman33/levir-cd/LEVIR CD`. Adapter ce chemin à son environnement.

## Sources complémentaires

| Source | Utilisation | Provenance documentée |
|---|---|---|
| Coordonnées LEVIR-CD | Association des scènes à leurs emprises géographiques | Fichier `LEVIR_CD_name_coords.json` : 637 entrées ; fourni par l'équipe |
| Annual NLCD | Contexte d'occupation du sol à 30 m, après détection ou analyse territoriale indépendante | [USGS / MRLC](https://www.mrlc.gov/data-services-page) |
| NAIP | Test externe Baseline : trois paires 2018/2022, avec annotations d'équipe | Source de travail `naip-anotation` sur Kaggle ; lien public des annotations non confirmé |
| WHU-CD | Test externe Baseline : images 2012/2016 | Copie Kaggle configurée dans le notebook ; disponibilité actuelle du téléchargement non vérifiée |

Les sources complémentaires ne remplacent pas les partitions de LEVIR-CD. NLCD n'est pas une entrée du modèle Baseline et ne constitue pas une vérité terrain de changements de bâtiments.

## Accès et organisation

1. Récupérer LEVIR-CD via le lien officiel et respecter les conditions d'utilisation.
2. Respecter l'organisation décrite dans [dataset_structure.md](dataset_structure.md).
3. Adapter les chemins des notebooks à Google Colab, Kaggle ou l'environnement local.
4. Pour les données supplémentaires, demander à l'équipe les copies correspondant aux expériences.

Les données brutes, checkpoints et fichiers volumineux ne sont pas fournis dans ce dossier.

## Documentation

- [Structure des données](dataset_structure.md)
- [Statistiques LEVIR-CD](dataset_statistics.csv)
- [Méthodologie du projet](../02_Project_Documentation/methodology.md)
- [Pipeline général du projet](../02_Project_Documentation/project_pipeline.md)

Sources : `label_statistics.csv` et notebook Baseline de l'archive d'équipe du 26/12/2026 ; [README des expériences de pertes](https://github.com/nounahmeryem-commits/Urban_Change_Detection/tree/main/06_Loss_Experiments) consulté le 28/12/2026.
