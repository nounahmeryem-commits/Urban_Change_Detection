# Poids des modèles du projet
- `best_model_seed_42.pth` : CNN siamois, seed 42, époque 36, poids réels du dépôt.
- `unet_meilleur.pt` : copie exacte du fichier `meilleur.pt.zip` transmis par l’équipe le 1er janvier 2027. Format PyTorch ZIP interne, state_dict ; chargement strict de l’architecture `models/siamese_unet.py` et seuil 0,40. Ne pas extraire ce fichier.
- Le Gradient Boosting est fourni dans `models/baseline/feature_boosting/feature_boosting.joblib`.
Ne charger que les fichiers issus de vos propres entraînements et dont la provenance est connue.
