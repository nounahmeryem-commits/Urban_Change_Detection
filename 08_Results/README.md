# 08 — Comparaison finale des modèles

## Objectif

Synthèse des résultats de LEVIR-CD obtenus par l'équipe au moyen d'une référence
classique, du Gradient Boosting, du Siamese CNN et du Siamese U-Net V2 avec Dice.

## Résultats et statut de vérification

| Model | Precision | Recall | F1-score | IoU | Evidence |
| --- | --- | --- | --- | --- | --- |
| Optimized Combined Baseline | 14.07 % | 20.66 % | 16.74 % | 9.14 % | Manifeste test relu et métriques recalculées |
| Multi-scale Feature Gradient Boosting | 22.97 % | 57.46 % | 32.82 % | 19.63 % | Manifeste test vérifié ; sélection sur validation ; test exploratoire |
| Siamese CNN | 69.38 % | 66.18 % | 67.74 % | 51.22 % | CSV final relu ; concordance avec la matrice archivée |
| Siamese U-Net V2 (Dice) | 90.76 % | 87.42 % | 89.06 % | 80.27 % | Manifeste test relu ; effectifs et JSON concordants |

Les 128 scènes de 1024 × 1024 pixels (134 217 728 pixels, 6 837 404 changements annotés)
sont la référence de comparaison des trois méthodes à effectifs vérifiés.
L'égalité des noms et des effectifs par scène entre la méthode classique et le U-Net
a été vérifiée dans le notebook original. Revalidation de ces manifestes lors de
cette exécution : **oui**.
Le manifeste Gradient Boosting a été relu et les 128 noms, effectifs d'annotations et métriques concordent avec la référence. Cela ne constitue pas une vérification pixel à pixel des masques. Ses prédictions visuelles ne sont pas disponibles ici.

## Fichiers

- `01_model_comparison.ipynb` : notebook organisé, sources, contrôles et graphiques.
- `metrics/model_comparison.csv` : métriques et statut de chaque méthode.
- `metrics/confusion_counts.csv` : effectifs exacts disponibles.
- `metrics/change_area_comparison.csv` : surfaces nominales dérivées.
- `metrics/change_area_per_image_available_models.csv` : créé seulement quand des manifestes sont relus.
- `metrics/selected_scenes_comparison.csv` : effectifs des quatre scènes étudiées.
- `metrics/comparison_protocol.csv`, `metrics/source_provenance.csv` : audit et provenance.
- `visualizations/` : graphiques agrégés.
- `conclusion.md` : synthèse et limites.

## Reproductibilité

Exécuter le notebook dans Google Colab (CPU suffisant). Les archives numériques
intégrées permettent de calculer les principaux résultats sans accès au dépôt ;
activer la revalidation pour relire les fichiers GitHub et Drive.
Les modèles et données sont lus en lecture seule. La reproduction qualitative
facultative nécessite les patches LEVIR-CD, test_examples_dice.npz et le checkpoint
CNN avec sa normalisation. Ces éléments restent privés ou dans leurs dossiers
sources existants et ne sont pas republiés ici.

## Limites et publication

Voir conclusion.md. Les résultats de référence sont exploratoires lorsque le test
a été consulté auparavant. Aucun nouvel entraînement n'a été réalisé.
Les résultats de 03, 04, 05, 06 et 07 ne sont ni écrasés ni recopiés. Seuls les
nouveaux résultats agrégés du dossier 08 sont exportés. Les visuels privés,
les patches, les masques, les checkpoints et les archives ne sont pas inclus
dans le paquet public.
