# UrbanVision AI

**Détection des changements urbains et analyse du territoire à partir d'images aériennes multitemporelles**

Projet Deep Learning 2026–2027, Big Data et Intelligence Artificielle, ENSA Tétouan

## Pipeline du projet

![Pipeline de détection des changements urbains](images/pipeline.png)

## Interface

![Page d'accueil de l'interface UrbanVision AI](images/interface_accueil.png)

![Exploration : comparateur avant/après et localisation](images/interface_exploration.png)

---

## Sommaire

- [Présentation](#présentation)
- [Données](#données)
- [Méthodes](#méthodes)
- [Résultats](#résultats)
- [Analyse territoriale](#analyse-territoriale)
- [Application web](#application-web)
- [Installation et lancement](#installation-et-lancement)
- [Limites](#limites)
- [Perspectives](#perspectives)
- [Équipe](#équipe)

## Présentation

UrbanVision AI compare deux images aériennes d'une même zone, prises à deux dates différentes, et repère automatiquement les changements de bâtiments. La sortie est un masque binaire (segmentation).

Les principales difficultés sont les variations sans rapport avec le bâti (saison, éclairage, ombres, végétation), le fort déséquilibre entre pixels stables et changés, et la petite taille des bâtiments.

## Données

| Source | Contenu | Rôle |
|---|---|---|
| LEVIR-CD | 637 paires RGB 1024 × 1024, 0,5 m/pixel, Texas | Entraînement, validation, test |
| NAIP | Images aériennes d'Austin, 2018 et 2022 | Test externe, interface |
| WHU-CD | Images 2012 et 2016, 0,2 m/pixel | Test de généralisation |
| Annual NLCD / NLCD | Occupation du sol à 30 m | Analyse et prédiction |
| USGS 3DEP | Altitude | Prédiction |

Séparation officielle de LEVIR-CD :

| Partition | Paires | Pixels changés |
|---|---|---|
| Entraînement | 445 | 4,59 % |
| Validation | 64 | 4,20 % |
| Test | 128 | 5,09 % |

**Prétraitement :**

- Masques binarisés (changement si la valeur est ≥ 128).
- Découpage en fenêtres 256 × 256.
- Augmentations géométriques synchronisées sur T1, T2 et le masque.
- Pour le U-Net : normalisation ImageNet, variations de couleur séparées par date (selon la configuration) et tirage ciblé sur les pixels changés une fois sur deux.

Trois paires de tuiles NAIP ont aussi été annotées manuellement avec makesense.ai (format COCO JSON).

## Méthodes

1. **Différence d'images** : cinq variantes (brute, seuil optimisé, histogram matching, correction d'illumination, combinée).
2. **Gradient Boosting multi-échelle** : `HistGradientBoostingClassifier` sur 35 caractéristiques.
3. **CNN siamois** : encodeur partagé de trois blocs, différence absolue, convolution 1 × 1 (93 825 paramètres).
4. **U-Net siamois** : encodeur ResNet18 pré-entraîné sur ImageNet, différences à cinq niveaux, décodeur à connexions de saut (14 325 729 paramètres).

Deux configurations du U-Net ont été entraînées :

- **Configuration A** : étude des fonctions de perte (BCE, BCE pondérée, Dice, BCE + Dice).
- **Configuration B** : perte BCE + Dice, variations de couleur et tirage ciblé. C'est le **modèle intégré à l'interface** (seuil 0,40).

Les protocoles de A et B diffèrent : leurs scores se comparent avec prudence.

## Résultats

### Comparaison principale sur le test LEVIR-CD (%)

| Méthode | Précision | Rappel | F1 | IoU |
|---|---|---|---|---|
| Baseline combinée | 14,07 | 20,66 | 16,74 | 9,14 |
| Gradient Boosting | 22,97 | 57,46 | 32,82 | 19,63 |
| CNN siamois (seuil 0,30) | 69,38 | 66,18 | 67,74 | 51,22 |
| **U-Net siamois (A, Dice)** | **90,76** | **87,42** | **89,06** | **80,27** |

> Environ 95 % des pixels sont stables : l'accuracy seule est trompeuse. Le F1-score et l'IoU de la classe « changement » sont les indicateurs principaux.

### Fonctions de perte (U-Net, configuration A, test, %)

| Perte | Précision | Rappel | F1 | IoU |
|---|---|---|---|---|
| Dice (retenue) | 90,76 | 87,42 | 89,06 | 80,27 |
| BCE + Dice | 90,26 | 88,41 | 89,33 | 80,71 |
| BCE | 90,00 | 87,66 | 88,82 | 79,88 |
| BCE pondérée | 86,84 | 90,08 | 88,43 | 79,26 |

La perte Dice a été choisie sur la validation. BCE + Dice fait légèrement mieux sur le test, mais la choisir pour cette raison reviendrait à sélectionner le modèle sur le test.

### Modèle de l'interface (configuration B, %)

| Partition | Précision | Rappel | F1 | IoU |
|---|---|---|---|---|
| Validation | 90,7 | 89,7 | 90,2 | 82,1 |
| Test | 90,1 | 88,7 | 89,4 | 80,8 |

### Généralisation sans réentraînement (F1, %)

| Méthode | NAIP | NAIP harmonisé | WHU-CD | WHU-CD harmonisé |
|---|---|---|---|---|
| Baseline combinée | 7,26 | 7,07 | 24,79 | 25,73 |
| Gradient Boosting | 19,46 | 11,53 | 42,74 | 38,96 |
| U-Net (B) | 30,90 | 43,35 | 72,16 | 68,58 |

Le U-Net généralise le mieux, mais seulement partiellement. Ces comparaisons restent indicatives, et le test NAIP ne porte que sur trois tuiles aux annotations incomplètes.

## Analyse territoriale

- **Sud-est d'Austin (2002–2018)** : la part aménagée passe de 5,70 % à 33,22 %.
- **Nord d'Austin (2011–2021)** : gain net d'aménagement d'environ 1 307 ha.
- **Potentiel d'aménagement** : un modèle distinct (Gradient Boosting + relief) estime quelles cellules de 30 m non aménagées le seront huit ans plus tard. Sur le test 2010→2018, il obtient une AUC de 0,784 et une précision moyenne de 0,318. Les cartes sont projetées à l'horizon 2032.

Ce potentiel est un classement relatif, pas une certitude : zonage, permis, prix, réseaux et risques sont ignorés.

## Application web

Frontend en HTML, CSS et JavaScript, backend Python avec FastAPI.

| Module | Rôle |
|---|---|
| Observatoire | Exploration d'Austin, modes Utilisateur et Contrôleur |
| Analyse IA | Inférence réelle sur un exemple ou une paire importée |
| Laboratoire | Présentation des résultats archivés |

```text
Navigateur (Observatoire, Analyse IA, Laboratoire)
        │  POST /api/predict
        ▼
FastAPI (app.py) : validation des images et paramètres
        ▼
inference.py : Baselines, Gradient Boosting, CNN, U-Net
        ▼
Masque, superposition, statistiques et métriques
```

| Route | Rôle |
|---|---|
| `GET /api/models` | Modèles disponibles et seuils |
| `GET /api/demos` | Exemples fournis |
| `POST /api/predict` | Inférence (vérité terrain et résolution facultatives) |

**Images importées :** les deux images doivent avoir les mêmes dimensions (16 à 2048 pixels de côté, 18 Mio au plus) et être déjà alignées, car aucun recalage automatique n'est réalisé.

La carte de potentiel 2032 n'est pas encore intégrée à l'interface.

## Installation et lancement

Prérequis : Windows et Python 3.12.

1. Exécuter `INSTALLER_WINDOWS.bat`.
2. Exécuter `LANCER_WINDOWS.bat`.
3. Ouvrir <http://127.0.0.1:8000/>.

Commande de lancement équivalente :

```bash
python -m uvicorn app:app --host 127.0.0.1 --port 8000
```

Les tests se trouvent dans `tests/test_api.py` (sept tests, documentés comme réussis).

## Limites

- Seuls les changements de bâtiments sont détectés.
- Les protocoles d'entraînement diffèrent entre modèles, et le U-Net n'a été entraîné qu'avec une seule graine.
- Les tests (LEVIR-CD et prédiction) ont été consultés pendant le développement : les scores peuvent être optimistes.
- La généralisation est nettement plus faible sur NAIP.
- Le NLCD à 30 m ne permet pas de mesurer des surfaces de bâtiments.
- LEVIR-CD est destiné à la recherche.

## Perspectives

- Annoter davantage d'images NAIP et affiner le modèle sur ce domaine.
- Répéter les entraînements sur plusieurs graines.
- Améliorer la détection des très petits changements et réduire les fausses alertes.
- Intégrer la carte de potentiel 2032 et ajouter d'autres territoires.
- Déployer l'application en ligne avec contrôle des accès et des fichiers importés.

## Équipe

**Réalisé par :** Meryem NOUNAH, Nouhaila GHOULAM, Insaf FERGANI, Sara HADI

**Encadré par :** Pr. Anass BELCAID
