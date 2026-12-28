# Structure et convention du dataset

## Arborescence attendue

```text
LEVIR-CD/
├── train/
│   ├── A/       # Images T1 : 445
│   ├── B/       # Images T2 : 445
│   └── label/   # Masques : 445
├── val/
│   ├── A/       # 64
│   ├── B/       # 64
│   └── label/   # 64
└── test/
    ├── A/       # 128
    ├── B/       # 128
    └── label/   # 128
```

Le nom du dossier racine est indicatif. Les sous-dossiers correspondent à la structure validée dans le notebook Baseline.

| Élément | Format et rôle |
|---|---|
| A | Image RGB T1, PNG, 1024 × 1024 |
| B | Image RGB T2, PNG, 1024 × 1024 |
| label | Masque de référence PNG, mêmes dimensions |
| Appariement | Même nom de fichier dans A, B et label (p. ex. `train_1.png`) |
| Cible | 0 : inchangé ; 1 : changé, après binarisation |

## Partitions

| Partition | Paires | Pixels annotés | Pixels changés | Ratio changement |
|---|---:|---:|---:|---:|
| Train | 445 | 466 616 320 | 21 412 971 | 4,59 % |
| Validation | 64 | 67 108 864 | 2 816 268 | 4,20 % |
| Test | 128 | 134 217 728 | 6 837 404 | 5,09 % |

Soit 637 paires, 1 274 images RGB et 637 masques. Le CSV associé contient les ratios sous forme décimale (0 à 1). Ces valeurs concernent le dataset avant découpage.

## Règles de préparation et de qualité

- Vérifier les noms, dimensions, alignement spatial et correspondances image-masque.
- Conserver les partitions officielles : aucune scène ni patch d'une scène ne doit passer d'une partition à une autre.
- Le traitement classique part des scènes complètes ; le Siamese CNN utilise des patches fixes de 256 × 256. Le Siamese U-Net V2 utilise des crops de 256 × 256 à l’entraînement et conserve les scènes entières pour la validation et le test. Le Gradient Boosting réalise son propre échantillonnage de pixels et calcul de caractéristiques multi-échelles.
- Les masques du notebook Baseline présentent les valeurs brutes 0, 156, 254 et 255. La règle appliquée est `gris > 127` (0/1). Les niveaux intermédiaires non standards doivent être confirmés avec l'équipe avant publication ; ne pas les assimiler à des classes supplémentaires.
- Pour les réseaux, synchroniser les transformations géométriques sur T1, T2 et le masque ; limiter l'augmentation au train. Le CNN utilise les statistiques RGB du train et le U-Net V2 la normalisation ImageNet. Les détails effectifs sont à lire dans chaque notebook.
- Si nécessaire, réassembler les patches en scènes avant la comparaison des métriques au niveau pixel.

**Source :** notebook exécuté `03_Baseline/01_Baseline_Urban_Change_Detection.ipynb` sur GitHub, export local `03_Baseline/label_statistics.csv` dans l'archive du 26/12/2026 et [protocole des pertes V2](https://github.com/nounahmeryem-commits/Urban_Change_Detection/tree/main/06_Loss_Experiments).
