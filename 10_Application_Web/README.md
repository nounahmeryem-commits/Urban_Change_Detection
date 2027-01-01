# UrbanVision AI — Interface connectée aux modèles

Version locale de l'observatoire existant, avec un laboratoire d'inférence **réelle** via FastAPI. Le U-Net est désormais livré avec le checkpoint de l'équipe. Les fichiers du dépôt original ne sont pas modifiés.

## 1. Installation sous Windows (Python 3.12 recommandé)

1. Extraire le ZIP.
2. Dans le dossier extrait `UrbanVision_AI_Connectee`, exécuter `INSTALLER_WINDOWS.bat`. Ce script crée un environnement virtuel et installe les dépendances + PyTorch CPU.
3. Exécuter `LANCER_WINDOWS.bat`, attendre le démarrage.
4. Ouvrir **http://127.0.0.1:8000/** puis cliquer sur **Analyse IA**. Garder la fenêtre du terminal ouverte.

Si Python 3.12 n'est pas installé, l'installer depuis https://www.python.org/downloads/ et vérifier que le lanceur `py` est disponible.

### Commandes équivalentes (PowerShell)

```powershell
py -3.12 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe -m pip install torch==2.6.0 torchvision==0.21.0 --index-url https://download.pytorch.org/whl/cpu
.\.venv\Scripts\python.exe -m uvicorn app:app --host 127.0.0.1 --port 8000
```

Sous Linux/macOS, avec Python 3.12 : créer le venv avec `python3.12 -m venv .venv`, utiliser `.venv/bin/python` pour les commandes. Sur macOS, installer torch/torchvision depuis PyPI standard au lieu de l'index CPU Linux/Windows.

> Ne pas simplement ouvrir index.html en double-cliquant : il affichera le dashboard, mais l'inférence exige le backend. Le programme est local ; GitHub Pages et le site statique ChatGPT ne peuvent pas exécuter ce serveur Python.

## 2. Modèles et poids

| Modèle | Fichier utilisé | Seuil par défaut | Statut |
|---|---|---:|---|
| Baseline originale, optimisée, améliorée, normalisée, combinée | `models/baseline/baseline.py` et `inference_config.json` | 50 / 105 / 75 / 93 / 55 | Code original fourni |
| Multi-scale Feature Gradient Boosting | `models/baseline/feature_boosting/feature_boosting.joblib` | 0,70 | Vrais poids fournis ; scikit-learn 1.6.1 |
| CNN siamois | `models/siamese_cnn.py` + `models/weights/best_model_seed_42.pth` | 0,30 | Vrais poids fournis (seed 42, époque 36) |
| U-Net siamois ResNet18 V2 | `models/siamese_unet.py` + `models/weights/unet_meilleur.pt` | 0,40 | Architecture et poids fournis par l’équipe |

Les modèles sont chargés en mode évaluation, sans entraînement ni poids aléatoires. Le seuil est modifiable pour une exploration, mais les scores de test historiques restent attachés au protocole de leur expérimentation.

### U-Net connecté

Le fichier `models/weights/unet_meilleur.pt` est la copie exacte du checkpoint `meilleur.pt.zip` transmis par l'équipe le 1er janvier 2027 (57 405 849 octets, SHA-256 `785f4f78e0cf5b3717ed8aca12b95b3407aaabc110296a84c8a1feb59ed1cb58`). Le format PyTorch est une archive ZIP interne : ne pas l'extraire. Le modèle est chargé strictement sur CPU ou GPU, sans téléchargement de poids ni réentraînement. Architecture Siamese U-Net ResNet18, normalisation ImageNet et seuil 0,40 documenté. Le chargement strict valide la compatibilité des tenseurs, pas à lui seul la provenance d'une expérience particulière.

Pour mettre à jour l'ancienne application sans la réinstaller, il suffit de copier le checkpoint dans `models/weights/unet_meilleur.pt` et de redémarrer le serveur. Le menu détectera automatiquement le modèle. Cette nouvelle archive contient déjà le fichier.

## 3. Utiliser l'interface

- **Observatoire :** dashboard Austin 2018–2022 et mode Contrôleur historique.
- **Analyse IA :** exemple LEVIR-CD annoté, tuiles Austin ou deux images personnelles.
- Choisir le modèle, son seuil, éventuellement la résolution spatiale (m/pixel).
- Cliquer sur Calculer les changements. Le backend calcule le masque, la superposition rouge, les pixels changés, le pourcentage et les régions connexes. Télécharger le masque et l'image de sortie.
- Pour une paire avec vérité terrain, les métriques **de cette paire** et la matrice de confusion sont calculées à partir des pixels. Elles ne remplacent pas les résultats sur le jeu de test complet.

Les images doivent correspondre au même secteur, être co-enregistrées et avoir les mêmes dimensions. Aucun recalage ni géocodage automatique n'est réalisé. Les modèles profonds utilisent des tuiles 256 × 256 (padding en bordure) sans modifier la résolution : les résultats de ce mode d'inférence peuvent différer de l'évaluation plein format. Aucune harmonisation NAIP automatique. Les régions connexes ne sont pas un comptage de bâtiments. La surface réelle n'est calculée que si la résolution déclarée est connue (m/pixel, pixels carrés). Les annotations Austin sont incomplètes : pas de métriques automatiques sur la totalité de la zone. Les cartes et limites du dashboard scientifique restent inchangées.

## 4. Architecture

```text
Navigateur (HTML / CSS / JS)
  ├── Observatoire existant
  └── Analyse IA
      │ POST /api/predict (multipart)
      ▼
FastAPI (app.py)
      │ Validation des images et paramètres
      ▼
inference.py ──► Baseline / Gradient Boosting / CNN / U-Net
      │
      ▼
Masque calculé + superposition + statistiques + métriques si GT
      │ JSON
      ▼
Dashboard interactif
```

- `GET /api/models` : modèles détectés et seuils.
- `GET /api/demos` : exemples disponibles.
- `POST /api/predict` : inférence avec `model`, `threshold` facultatif, `demo` ou `before` + `after` en fichiers, `ground_truth` et `pixel_size_m` facultatifs.
- `http://127.0.0.1:8000/docs` : documentation interactive OpenAPI.

## 5. Mise en ligne et GitHub

Cette version locale ne publie rien automatiquement. Pour la partager en lien public, héberger **le serveur FastAPI et le frontend ensemble** sur un serveur compatible Python/CPU (ou GPU selon charge), avec les poids, les dépendances et une commande de démarrage telle que `uvicorn app:app --host 0.0.0.0 --port $PORT` sous Linux. Pour une exposition réelle, ajouter les quotas et limites de requêtes, la gestion des accès, les contrôles des fichiers importés et la politique de suppression adaptée. Ne pas publier de données privées.

Dans le dépôt GitHub actuel, importer ce dossier sous un nouveau nom, p. ex. `10_Application` (le dépôt comprend maintenant `09_Prediction`). Ne pas remplacer les notebooks et les dossiers des modèles. Exclure `.venv`, `__pycache__` et les poids volumineux/privés selon la politique du projet. Les poids Baseline/CNN proviennent des archives du dépôt du 28 décembre 2026 ; les poids U-Net proviennent du fichier transmis le 1er janvier 2027.

## 6. Vérification

Tests automatisés : quatre pipelines réels (baseline combinée, Gradient Boosting, CNN, U-Net) sur une paire LEVIR-CD de 256 × 256 ; une vérification distincte simule également la situation où le checkpoint U-Net manque. Les tests comparent les tailles et la cohérence des statistiques. Ce n'est pas une nouvelle évaluation globale des modèles.

```powershell
.\.venv\Scripts\python.exe -m pip install httpx
.\.venv\Scripts\python.exe -m unittest discover -s tests -v
```
