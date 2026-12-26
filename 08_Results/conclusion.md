# Conclusion générale

## Comparaison quantitative

| Model | Precision | Recall | F1-score | IoU | Evidence |
| --- | --- | --- | --- | --- | --- |
| Optimized Combined Baseline | 14.07 % | 20.66 % | 16.74 % | 9.14 % | Manifeste test relu et métriques recalculées |
| Multi-scale Feature Gradient Boosting | 22.97 % | 57.46 % | 32.82 % | 19.63 % | Manifeste test vérifié ; sélection sur validation ; test exploratoire |
| Siamese CNN | 69.38 % | 66.18 % | 67.74 % | 51.22 % | CSV final relu ; concordance avec la matrice archivée |
| Siamese U-Net V2 (Dice) | 90.76 % | 87.42 % | 89.06 % | 80.27 % | Manifeste test relu ; effectifs et JSON concordants |

La référence classique **Optimized Combined Baseline** (seuil 55, noyau 5) est celle sélectionnée
sur validation dans best_baseline.json, distincte de **Optimized Baseline** (seuil 105, noyau 1).
Le Gradient Boosting améliore le F1 publié de 16.08 points par rapport à la référence classique.
Le manifeste Gradient Boosting a été relu et les 128 noms, effectifs d'annotations et métriques concordent avec la référence. Cela ne constitue pas une vérification pixel à pixel des masques. Ses prédictions visuelles ne sont pas disponibles ici.

Le Siamese U-Net V2 avec Dice Loss est la configuration au meilleur F1 parmi les
configurations rapportées, et dépasse le Siamese CNN retenu de 21.32 points.
Dice a été sélectionnée sur la validation, non par maximisation du test.
La comparaison porte sur des configurations différentes (architecture, perte, échantillonnage et entraînement).

## Analyse des surfaces

Surface annotée nominale cumulée : 1.709 km².

- **Optimized Combined Baseline** : 2.510 km² (erreur nette +46.82 %).
- **Multi-scale Feature Gradient Boosting** : 4.275 km² (erreur nette +150.10 %).
- **Siamese CNN** : 1.631 km² (erreur nette -4.61 %).
- **Siamese U-Net V2 (Dice)** : 1.647 km² (erreur nette -3.67 %).

Le U-Net réduit nettement l'erreur de surface par rapport à la référence classique
et au CNN. Une compensation entre faux positifs et faux négatifs reste possible.
Ces surfaces nominales ne représentent pas une mesure territoriale géoréférencée.

## Analyse qualitative et limites

Les quatre scènes communes archivées mettent en évidence la diminution des faux positifs
et la meilleure délimitation de nombreux bâtiments avec le U-Net. Elles ne constituent
pas un échantillon représentatif. La scène test_59.png (230 pixels changés annotés,
aucune détection U-Net) illustre les limites sur les très petits changements.

- Baseline classique : test à caractère exploratoire (déjà inspecté).
- CNN : trois seeds disponibles selon un protocole distinct ; comparaison finale à seed 42,
  seuil 0,30 sélectionné sur validation.
- U-Net V2 : une seed par fonction de perte ; différences d'environnement d'entraînement.
- CNN : totaux test concordants ; pas de manifeste complet par image dans les données exploitées.
- Gradient Boosting : voir le statut d'audit explicite ci-dessus.
- NLCD : étude contextuelle indépendante, pas une validation de LEVIR-CD.

Dans ce cadre, le Siamese U-Net V2 (Dice) constitue le choix recommandé parmi
les configurations dont les résultats sont vérifiés. Une comparaison architecturale
contrôlée nécessiterait des protocoles identiques et des répétitions supplémentaires.
