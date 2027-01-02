# Prédiction du potentiel d'aménagement à l'horizon 2032

Le script `prediction.py` estime quelles parcelles non aménagées du sud-est d'Austin (Texas) ont le plus de chances d'être aménagées d'ici 2032. Il utilise l'occupation du sol (NLCD), le relief (USGS 3DEP) et un modèle Gradient Boosting, sur des cellules de 30 m.

Ce modèle est distinct des réseaux de détection de changements (CNN, U-Net) du projet.

## Fonctionnement

1. **Téléchargement des cartes NLCD** (service WCS du MRLC) pour 1986, 1994, 2002, 2010, 2016, 2018 et 2024.
2. **Téléchargement du relief** (`3dep-seamless`, via Microsoft Planetary Computer), puis calcul de la pente.
3. **Construction des variables** pour les cellules non aménagées (hors eau et hors données manquantes).
4. **Test temporel** du modèle.
5. **Réapprentissage** sur toutes les périodes et application à la carte 2024.
6. **Export** des cartes de potentiel.

## Zones

| Zone | Longitude | Latitude |
|---|---|---|
| Région d'apprentissage (`ZONE`) | -97,85 à -97,60 | 30,05 à 30,25 |
| Zone d'étude (`BBOX`) | -97,725 à -97,710 | 30,150 à 30,165 |

## Variables du modèle

Les classes NLCD 21 à 24 sont considérées comme aménagées.

| Variable | Description |
|---|---|
| `classe` | Classe NLCD de la cellule |
| `distance_amenage` | Distance à la zone aménagée la plus proche (m) |
| `distance_centre` | Distance au centre d'Austin (m) |
| `distance_eau` | Distance à l'eau la plus proche (m) |
| `amenage_5`, `amenage_15`, `amenage_35` | Part aménagée dans des fenêtres d'environ 150, 450 et 1 050 m de côté |
| `recent_5`, `recent_15`, `recent_35` | Part aménagée au cours des 8 dernières années, mêmes fenêtres |
| `altitude`, `pente` | Relief (pente en degrés) |

**Cible :** la cellule, non aménagée au départ, est-elle aménagée 8 ans plus tard ?

## Modèle et validation

`HistGradientBoostingClassifier` : `learning_rate=0.05`, `max_iter=200`, `min_samples_leaf=200`, `random_state=42`.

| Étape | Apprentissage | Application |
|---|---|---|
| Test | 1994→2002 et 2002→2010 | 2010→2018 |
| Carte finale | les trois périodes | 2024 (horizon 2032) |

Résultats du test rapportés dans le rapport du projet :

| AUC | Précision moyenne | Mieux classées |
|---|---|---|
| 0,784 | 0,318 | 34,5 % |

« Mieux classées » : parmi les cellules les mieux notées (autant qu'il y a eu d'aménagements réels), la part effectivement aménagée.

## Installation

Une connexion internet est nécessaire pour télécharger les données.

```bash
pip install numpy pandas matplotlib scipy scikit-learn rasterio pyproj requests pystac-client planetary-computer
```

## Exécution

```bash
python prediction.py
```

## Sorties

Le script affiche les métriques du test, le nombre de cellules non aménagées de la zone d'étude et les surfaces par niveau (ha). Il crée dans le dossier courant :

| Fichier | Contenu |
|---|---|
| `potentiel.png` / `potentiel.npy` | Carte de toute la région |
| `potentiel_zone_etude.png` / `potentiel_zone_etude.npy` | Carte de la zone d'étude |

| Valeur | Niveau | Définition (sur les cellules non aménagées de la région) |
|---|---|---|
| 0 | Aménagé ou eau | Exclu de la prédiction |
| 1 | Faible | 70 % les moins bien notées |
| 2 | Moyen | Les 20 % suivants |
| 3 | Élevé | 10 % les mieux notées |

## Limites

- Le potentiel est **relatif** : « Élevé » n'est pas une certitude d'aménagement.
- Le zonage, les permis, les prix, les réseaux et les risques ne sont pas pris en compte.
- La résolution de 30 m ne permet pas d'identifier des bâtiments individuels.
- Les performances restent modestes, et le jeu de test a été consulté pendant le développement.
