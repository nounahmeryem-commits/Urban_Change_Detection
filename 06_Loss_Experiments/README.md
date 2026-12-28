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
- version_2/unet_dependencies/ contient les deux copies V2 du modele et du script du membre 3, utilisees par les experiences du membre 4. Le module 05 conserve le travail original du membre 3.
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

Les experiences V2 reutilisent les copies figees dans ce module :

- version_2/unet_dependencies/model.py
- version_2/unet_dependencies/train.py

Ces deux fichiers sont les dependances initialement ajoutees par Nouhaila dans
05_Siamese_UNet/version_2 (commit 14ff7f4), deplacees **sans modification de leur
contenu** (hors fins de ligne de Git). Le modele original du membre 3 reste
dans 05_Siamese_UNet, utilise en lecture seule pour V1.

### Reorganisation et integrite des resultats V2

Le nouveau chemin des dependances et les controles de compatibilite ne
modifient ni les hyperparametres, ni les calculs, ni les scores deja obtenus.
Les protocol.json historiques, checkpoints et tableaux restent inchanges.
Le controle de compatibilite autorise exclusivement les deux empreintes
SHA-256 historiques et reorganisees du script experimental si tous les
autres champs du protocole concordent. Les empreintes des fichiers Python sont
calculees avec fins de ligne LF pour retrouver les valeurs Colab sous Windows.

Pour verifier les fichiers publics sans GPU ni donnees :

```bash
python 06_Loss_Experiments/version_2/protocol_compat.py
```

Pour reproduire les experiences, recuperer la version reorganisee des scripts
et placer les checkpoints correspondants dans leurs dossiers d'origine.
Un ancien instantane Colab/Kaggle conserve ses chemins et son script historiques ;
le notebook Kaggle verifie la version du script effectivement chargee.
Ne pas ecraser les resultats historiques ni relancer automatiquement les
entrainements. La V1 requiert aussi les fichiers de preprocessing de l'equipe
mentionnes ci-dessus, non fournis par cette reorganisation.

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
