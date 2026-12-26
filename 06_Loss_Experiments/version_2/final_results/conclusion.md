
## 9. Conclusion générale

Cette étude a permis de comparer quatre fonctions de perte
pour la détection de changements urbains avec un Siamese U-Net
sur le dataset LEVIR-CD.

Les quatre expériences ont été réalisées avec un protocole
commun, un maximum de 50 époques et un mécanisme d'Early Stopping.

Dice a obtenu le meilleur F1-score sur validation (89,98 %)
et constitue le modèle sélectionné selon notre protocole.

Sur le dataset de test, BCE + Dice a obtenu les meilleurs
F1-score (89,33 %) et IoU (80,71 %) observés.

Weighted BCE améliore le rappel (90,08 %), mais génère
davantage de faux positifs. Dice présente la meilleure
précision (90,76 %).

L'analyse individuelle des images montre que les métriques
globales peuvent masquer certaines difficultés locales.
Les changements représentant moins de 0,1 % de la surface
d'une image restent particulièrement difficiles à détecter.

L'accuracy élevée doit donc être interprétée avec prudence
en raison du déséquilibre entre les classes.

### Limitations

- Difficulté de détection des changements de très faible superficie.
- Présence de faux positifs et de faux négatifs.
- Versions de PyTorch différentes entre Colab et Kaggle.
- Une seule exécution expérimentale par fonction de perte.
- Exploration du seuil de décision limitée à une grille discrète.
- Absence de démonstration de supériorité statistique entre les pertes.

### Perspectives

- Améliorer l'échantillonnage des petits changements.
- Étudier des fonctions de perte adaptées aux cas difficiles.
- Répéter les expériences avec plusieurs graines aléatoires.
- Évaluer la généralisation sur d'autres régions géographiques.
