# Méthodologie

## 1. Données et préparation

LEVIR-CD : 445 paires train, 64 validation et 128 test. Les images T1 et T2 sont appariées au masque de référence. Les partitions officielles sont conservées. Les contrôles et la binarisation sont décrits dans [la documentation des données](../01_Dataset/dataset_structure.md).

Les transformations ne sont pas identiques pour toutes les méthodes :

| Méthode | Préparation utilisée |
|---|---|
| Optimized Combined Baseline | Scènes 1024 × 1024 ; normalisation de luminance et traitement morphologique |
| Multi-scale Feature Gradient Boosting | Caractéristiques multi-échelles et échantillonnage supervisé de pixels |
| Siamese CNN | Patches fixes 256 × 256 ; normalisation avec les statistiques RGB du train |
| Siamese U-Net V2 | Crops 256 × 256 au train ; normalisation ImageNet ; scènes entières en validation/test |

Voir le [pipeline](project_pipeline.md) pour l'ordre des étapes. La documentation commune ne remplace pas les scripts de préparation propres à chaque modèle.

## 2. Baseline

La différence moyenne absolue des canaux RGB est seuillée pour obtenir un masque. Les cinq variantes sans entraînement et la référence supervisée sont :

| Méthode | Principe | Seuil / noyau |
|---|---|---|
| Original | Différence RGB brute | 50 / 1 |
| Optimized | Différence RGB, seuil optimisé sur validation | 105 / 1 |
| Improved | Histogram matching, flou gaussien et morphologie | 75 / 3 |
| Illumination Normalized | Normalisation de la luminance en LAB | 93 / 1 |
| Optimized Combined | Normalisation LAB et morphologie | 55 / 5 |
| Multi-scale Feature Gradient Boosting | Classificateur supervisé, 35 caractéristiques multi-échelles | 0,70 / 5 |

Gradient Boosting est entraîné sur 120 paires train échantillonnées (graine 42), avec 120 000 exemples de pixels à 35 caractéristiques. La configuration retient un seuil de probabilité de 0,70 et un noyau de 5, sélectionnés selon le F1 de validation. Parmi les cinq méthodes classiques sans entraînement, Optimized Combined Baseline constitue la référence retenue (seuil 55, noyau 5) ; elle est distincte de la méthode Optimized Baseline (seuil 105, noyau 1). Il s'agit de Machine Learning classique, pas de Deep Learning.

## 3. Siamese CNN

Deux branches à poids partagés extraient les caractéristiques de T1 et T2 ; leur combinaison permet la détection des changements. Le README CNN indique PyTorch, Adam, learning rate 0,001, batch 16, BCEWithLogitsLoss, 50 époques maximum et seeds 42, 123, 2026. Les entraînements, le prétraitement et l'évaluation ont leurs propres notebooks.

## 4. Siamese U-Net et fonctions de perte

Le modèle utilise une structure encodeur-décodeur avec connexions de saut pour reconstruire spatialement le masque. Le module 05 conserve le travail original du membre 3 ; le module 06 réutilise ce modèle pour les expériences de pertes. Les copies figées des dépendances V2 se trouvent dans `06_Loss_Experiments/version_2/unet_dependencies/`. Sur V2, les expériences comparent :

- BCE ;
- Weighted BCE ;
- Dice Loss ;
- combinaison BCE + Dice (0,5 / 0,5).

Le protocole V2 utilise une seed 42 et la validation pour la sélection du modèle et du seuil. Dice a été retenue sur le F1 de validation. BCE/Weighted BCE ont été entraînées sur Colab et Dice/BCE+Dice sur Kaggle selon le README des expériences.

## 5. Évaluation

Pour les pixels changés : TP = changement correctement détecté ; FP = faux changement ; FN = changement non détecté ; TN = absence de changement correctement détectée.

- Precision = TP / (TP + FP)
- Recall = TP / (TP + FN)
- F1 = 2 TP / (2 TP + FP + FN)
- IoU = TP / (TP + FP + FN)
- Accuracy = (TP + TN) / (TP + TN + FP + FN)

La classe changement est minoritaire. Prédire partout « inchangé » donnerait 94,91 % d'accuracy sur test mais un rappel et un F1 nuls : privilégier F1, IoU, Precision et Recall.

### Synthèse finale enregistrée sur LEVIR-CD

| Méthode | Precision | Recall | F1 | IoU |
|---|---:|---:|---:|---:|
| Optimized Combined Baseline | 14,07 % | 20,66 % | 16,74 % | 9,14 % |
| Multi-scale Feature Gradient Boosting | 22,97 % | 57,46 % | 32,82 % | 19,63 % |
| Siamese CNN | 69,38 % | 66,18 % | 67,74 % | 51,22 % |
| Siamese U-Net V2 (Dice) | 90,76 % | 87,42 % | 89,06 % | 80,27 % |

Source : [README 08_Results](https://github.com/nounahmeryem-commits/Urban_Change_Detection/tree/main/08_Results), consulté le 28/12/2026. Les chiffres CNN de la synthèse finale correspondent à l'évaluation seed 42, seuil 0,30, et non à la moyenne des trois seeds de son README (F1 moyen indiqué : 64,64 %). U-Net V2 (Dice) est retenu sur validation, au seuil 0,20 et avec seed 42. La synthèse du dossier 08 sert de référence : partir de ses métriques et de son protocole de comparaison plutôt que les recopier depuis les expériences intermédiaires.

Les manifestes contrôlés correspondent aux 128 scènes et aux effectifs d'annotations associés ; cela ne vaut pas contrôle pixel à pixel de tous les masques. Pour Gradient Boosting, le manifeste de test et les métriques concordent d'après les vérifications finales de l'équipe ; le statut de son test reste exploratoire. Les protocoles d'entraînement diffèrent : ces résultats comparent les configurations rapportées, et non les architectures à conditions strictement identiques.

## 6. Généralisation et contexte territorial

Le rapport Baseline documente NAIP (trois paires annotées) et WHU-CD, avec les paramètres LEVIR-CD figés et sans réentraînement. Les scores externes ne sont pas directement comparables entre jeux (résolutions, annotations et zones différentes).

Deux usages NLCD sont à distinguer :
- Baseline : interprétation des pixels changés avec les classes à 30 m (2002, 2006, 2010, 2014, 2018).
- Module 07 : comparaison indépendante de l'occupation du sol au nord d'Austin en 2011 et 2021 ; 25 305 pixels ayant changé de classe sur 189 280 pixels valides communs, soit environ 13,37 %. Ce résultat ne mesure pas uniquement l'urbanisation et ne valide pas les masques LEVIR-CD.

## Sources

[Baseline](https://github.com/nounahmeryem-commits/Urban_Change_Detection/tree/main/03_Baseline) · [CNN](https://github.com/nounahmeryem-commits/Urban_Change_Detection/tree/main/04_Siamese_CNN/04_Siamese_CNN) · [U-Net](https://github.com/nounahmeryem-commits/Urban_Change_Detection/tree/main/05_Siamese_UNet) · [Loss](https://github.com/nounahmeryem-commits/Urban_Change_Detection/tree/main/06_Loss_Experiments) · [NLCD](https://github.com/nounahmeryem-commits/Urban_Change_Detection/tree/main/07_NLCD_Analysis) · rapport Baseline et archive du 26/12/2026.
