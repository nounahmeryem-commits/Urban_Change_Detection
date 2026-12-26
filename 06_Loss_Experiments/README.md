# 06 - Loss Function Experiments

## Objectif

Etudier l'influence des fonctions de perte sur la detection
des changements de batiments avec un Siamese U-Net et LEVIR-CD.

L'architecture et le dataset du membre 3 sont reutilises.
La contribution du membre 4 concerne les experiences de pertes,
l'evaluation et l'analyse des erreurs.

## Fonctions de perte

- Binary Cross-Entropy (BCE)
- Weighted Binary Cross-Entropy
- Dice Loss
- BCE + Dice Loss (combinaison 0.5 / 0.5)

## Organisation

- Les fichiers a la racine correspondent a la version 1.
- version_2/ contient les experiences de reference.
- runs/ contient les historiques des experiences Colab.
- runs_kaggle/ contient les historiques des experiences Kaggle.
- final_results/ contient les resultats consolides et les graphiques.

Les fichiers comparison_results_v2.csv et
comparison_results_kaggle.csv sont complementaires.
Le fichier final_results/comparison_final.csv est la reference finale.

## Protocole experimental V2

- Dataset : LEVIR-CD.
- Train : 445 paires.
- Validation : 64 paires.
- Test : 128 paires.
- Taille des patches : 256 x 256.
- Seed utilisee : 42.
- Selection du seuil et du modele sur validation.
- Metriques : Precision, Recall, F1-score et IoU.

BCE et Weighted BCE ont ete entrainees sur Colab.
Dice et BCE + Dice ont ete entrainees sur Kaggle.

La fonction Dice est retenue selon son F1-score sur validation.

Les experiences utilisent une seule seed, contrairement aux
trois seeds prevues initialement. La combinaison effectivement
testee est BCE + Dice, sans ponderation de classes dans la BCE.

## Reproductibilite

Les experiences V1 necessitent les fichiers suivants :

- 02_Data_Preprocessing/config.py
- 02_Data_Preprocessing/02_dataset.py
- 05_Siamese_UNet/model.py

Les experiences V2 reutilisent :

- 05_Siamese_UNet/version_2/model.py
- 05_Siamese_UNet/version_2/train.py

Les donnees LEVIR-CD, les checkpoints et les fichiers de
predictions ne sont pas inclus dans ce depot public.

Ils doivent etre recuperes aupres de l'equipe et places dans
les chemins attendus par les notebooks pour reproduire
l'inference et les visualisations completes.

Les sorties des notebooks ont ete nettoyees pour la publication.
Les resultats statistiques restent disponibles dans final_results/.

## Reference du dataset

Chen et Shi, Remote Sensing, 12(10), 1662, 2020.
https://doi.org/10.3390/rs12101662

Dataset : https://justchenhao.github.io/LEVIR/
