# Pipeline du projet UrbanVision AI

![Pipeline global](architecture.png)

[Version modifiable dans Draw.io](architecture.drawio) · [Méthodologie détaillée](methodology.md) · [Données](../01_Dataset/README.md)

## Ordre logique d'exécution

1. **Données et exploration** : obtenir les 637 paires T1/T2 et leurs masques LEVIR-CD ; vérifier l'appariement, les dimensions, les annotations et le déséquilibre de classes. Conserver les partitions officielles (445 train, 64 validation, 128 test).
2. **Préparation des données** : binariser les annotations selon le protocole utilisé (seuil 127) et appliquer les transformations propres à chaque modèle. Il ne s'agit pas d'imposer un dataloader commun à l'équipe.
3. **Expérimentations parallèles** :
   - **03 — Baseline classique** : différence de pixels et optimisation ; référence finale Optimized Combined Baseline (seuil 55, noyau 5).
   - **03 — Gradient Boosting** : apprentissage supervisé sur caractéristiques multi-échelles ; seuil 0,70, noyau 5.
   - **04 — Siamese CNN** : patches fixes 256 × 256, normalisation RGB du train, entraînement, validation et test.
   - **05 — Siamese U-Net** : architecture et entraînement du modèle du membre 3.
   - **06 — Expériences de pertes** : comparaison V1/V2 ; V2 réutilise les copies figées des dépendances U-Net dans ce module, avec des crops 256 × 256 au train et des scènes entières en validation/test. Dice est retenue selon le F1 de validation.
4. **08 — Évaluation et comparaison finale** : évaluer les configurations sélectionnées sur validation sur les 128 scènes de test LEVIR-CD. Consolider les métriques pixel (Precision, Recall, F1, IoU), matrices de confusion, surfaces nominales et exemples qualitatifs disponibles.
5. **09 — Application interactive envisagée** : import des deux images, inférence à partir d'un modèle entraîné et présentation du masque. Les traits pointillés indiquent des intégrations prévues ; le schéma ne constitue pas une validation du fonctionnement de l'application.

## Analyses complémentaires

- **07 — NLCD** : source Annual NLCD (30 m), extraction et comparaison des classes d'occupation du sol au nord d'Austin entre 2011 et 2021. Cette étude est indépendante de l'évaluation LEVIR-CD et peut apporter un contexte territorial à l'application si elle y est intégrée.
- **Tests externes de la Baseline** : NAIP et WHU-CD sont des expériences complémentaires de généralisation, distinctes de la comparaison LEVIR-CD. Ils ne sont pas détaillés dans le schéma principal.

## Modifier le schéma

Télécharger [architecture.drawio](architecture.drawio), l'ouvrir dans [diagrams.net](https://app.diagrams.net/) et exporter la version PNG sous le nom `architecture.png` si le schéma est modifié. Les deux fichiers doivent rester synchronisés.

## Repères de reproduction

| Étape | Fichier ou dossier vérifié sur GitHub |
|---|---|
| Baseline | `03_Baseline/01_Baseline_Urban_Change_Detection.ipynb` |
| CNN | `04_Siamese_CNN/04_Siamese_CNN/` : notebooks 01 à 04, dataset.py, model.py et README |
| U-Net (membre 3) | `05_Siamese_UNet/01_siamese_unet.ipynb`, `model.py` et scripts originaux |
| Loss (membre 4) | `06_Loss_Experiments/` : notebooks 01 à 04, losses.py, train_experiments.py, version_2/ (dont unet_dependencies/) |
| NLCD | `07_NLCD_Analysis/01_nlcd_extraction.ipynb`, `02_nlcd_analysis.ipynb`, nlcd_extraction.py |
| Synthèse | `08_Results/01_model_comparison.ipynb`, metrics/, visualizations/ |

Les notebooks nécessitent les données et, selon le modèle, les checkpoints correspondants.


Source : [arborescence main](https://github.com/nounahmeryem-commits/Urban_Change_Detection), [README Loss](https://github.com/nounahmeryem-commits/Urban_Change_Detection/tree/main/06_Loss_Experiments), [README Results](https://github.com/nounahmeryem-commits/Urban_Change_Detection/tree/main/08_Results).
