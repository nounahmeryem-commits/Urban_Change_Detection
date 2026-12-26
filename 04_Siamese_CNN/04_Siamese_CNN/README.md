# Siamese CNN – Urban Change Detection

## 1. Objectif

Détecter les changements urbains à partir de deux images
satellitaires prises à des dates différentes, en utilisant
une architecture Siamese CNN.

## 2. Dataset

- Dataset : LEVIR-CD
- Taille des patches : 256 × 256 pixels
- Entrées : images RGB T1 et T2
- Sortie : masque binaire de changement

## 3. Configuration de l'entraînement

- Framework : PyTorch
- Optimiseur : Adam
- Learning rate : 0.001
- Batch size : 16
- Nombre maximal d'époques : 50
- Early stopping : 10
- Loss : BCEWithLogitsLoss
- Seuil de classification : 0.5
- Seeds : 42, 123 et 2026

## 4. Résultats sur le jeu de test

| Seed | Accuracy | Precision | Recall | F1-score | IoU |
|------|----------|-----------|--------|----------|-----|
| 42   | 96.94% | 82.63% | 50.53% | 62.71% | 45.68% |
| 123  | 97.12% | 83.39% | 54.28% | 65.76% | 48.99% |
| 2026 | 97.19% | 87.43% | 52.29% | 65.44% | 48.64% |

## 5. Résultats moyens

| Métrique | Moyenne | Écart-type |
|----------|---------|------------|
| Accuracy | 97.08% | 0.13% |
| Precision | 84.48% | 2.58% |
| Recall | 52.37% | 1.88% |
| F1-score | 64.64% | 1.68% |
| IoU | 47.77% | 1.82% |
| Specificity | 99.48% | 0.10% |

## 6. Interprétation

Le modèle présente une faible variation des performances
entre les trois seeds.

Le Seed 123 obtient le meilleur F1-score et la meilleure
IoU sur le jeu de test.

Le Seed 2026 obtient la meilleure précision et la plus
faible Test Loss.

Le Recall reste relativement faible, ce qui indique
qu'une partie importante des changements réels
n'est pas détectée.

L'Accuracy élevée doit être interprétée avec prudence
en raison du déséquilibre entre les pixels de changement
et les pixels sans changement.

## 7. Limites et améliorations

- Déséquilibre des classes.
- Changements réels partiellement détectés.
- Optimisation du seuil sur le jeu de validation.
- Utilisation éventuelle de Dice Loss ou Focal Loss.
- Amélioration de l'architecture du modèle.

## 8. Conclusion

Le Siamese CNN permet de détecter les changements
urbains sur le dataset LEVIR-CD.

Les résultats des trois entraînements constituent
une base expérimentale pour la comparaison avec
les autres architectures du projet.