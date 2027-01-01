# Siamese U-Net : détection de nouveaux bâtiments

Partie du membre 3 (Meryem Nounah) du projet Urban Change Detection.
Le modèle reçoit deux images d’une même zone (avant et après) et produit la carte des nouveaux bâtiments.

## Fichiers

| Fichier | Contenu |
|---|---|
| `model.py` | Architecture (`SiameseUNet`) et test des dimensions |
| `train.py` | Données, perte, entraînement, validation et test |
| `01_siamese_unet.ipynb` | Construction, test, entraînement et visualisation |

## Architecture

- Encodeur ResNet18 pré-entraîné, **partagé** entre les deux images.
- Différence absolue des caractéristiques à 5 niveaux.
- Décodeur U-Net avec *skip connections*.
- Sortie : logits `(N, 1, H, W)`, environ 14,3 M de paramètres.

## Installation

```bash
pip install torch torchvision numpy pillow
```

## Utilisation

Test des dimensions (sortie attendue : `(2, 1, 256, 256)`) :

```bash
python model.py
```

Entraînement, avec un GPU (`--data` contient `train/`, `val/` et `test/`, chacun avec `A/`, `B/` et `label/`) :

```bash
python train.py --data "chemin/LEVIR CD" --out modele --color-jitter
```

Utiliser un **nouveau dossier `--out`** pour chaque expérience. Sinon, l’entraînement précédent est repris.

Autre fonction de perte (membre 4) :

```python
import torch.nn.functional as F
from train import entrainer

entrainer("chemin/LEVIR CD", "exp_bce", jitter=True,
          loss_fn=F.binary_cross_entropy_with_logits)
```

## Entraînement

LEVIR-CD (445 / 64 / 128 paires), tuiles 256 × 256, perte BCE + Dice, AdamW (1e-4), décroissance cosinus sur 60 époques, EMA.
Tirage ciblé : une fois sur deux, la tuile est choisie autour d’un pixel changé, pour réduire le déséquilibre.
Le meilleur modèle et le seuil sont choisis sur la validation.

## Résultats

Modèle avec **tirage ciblé** et variations de couleur.

| Jeu | Précision | Rappel | F1 | IoU |
|---|---|---|---|---|
| LEVIR-CD entraînement | 0,907 | 0,905 | 0,906 | 0,828 |
| LEVIR-CD validation | 0,907 | 0,897 | 0,902 | 0,821 |
| LEVIR-CD test | 0,901 | 0,887 | 0,894 | 0,808 |
| NAIP original (3 tuiles) | 0,630 | 0,205 | 0,309 | 0,183 |
| NAIP harmonisé (3 tuiles) | 0,699 | 0,314 | 0,434 | 0,277 |
| WHU-CD original | 0,765 | 0,683 | 0,722 | 0,565 |
| WHU-CD harmonisé | 0,782 | 0,611 | 0,686 | 0,522 |

Seuil 0,4. Accuracy sur le test : 98,9 % (94,9 % sans aucune détection).
Les scores d’entraînement (F1 0,906) et de test (0,894) sont proches : pas de signe d’overfitting notable sur LEVIR-CD.

### Tests sur d’autres sources (sans réentraînement)

- **NAIP :** 3 paires de tuiles 2018/2022 annotées à la main, évaluées à 512 × 512.
- **WHU-CD :** zone de test 2012/2016 et son masque de changement, images ramenées de 0,2 m à 0,5 m, tuiles 512 × 512.

Sur NAIP, la version sans tirage ciblé avait obtenu un meilleur F1 (0,545 contre 0,434).

## Limites

- Seuls les bâtiments sont détectés.
- Les performances baissent sur d’autres sources d’images, comme NAIP.
- Le test NAIP est indicatif : 3 tuiles, annotation incomplète.

## Non inclus dans le dépôt

Les datasets, les poids (`.pt`) et les clés d’accès (Kaggle).
