# Vérification de l'intégration U-Net — 1er janvier 2027

- Poids envoyés par l'équipe : checkpoint PyTorch, 172 blocs de stockage ; copie exacte (57 405 849 octets).
- Chargement strict réussi avec PyTorch 2.6.0 CPU et torchvision 0.21.0 ; 14 325 729 paramètres entraînables dans l'architecture ; seuil 0,40.
- Les huit entrées du catalogue (cinq variantes baseline, Gradient Boosting, CNN, U-Net) sont disponibles.
- Les sept tests de `tests/test_api.py` ont réussi (avec httpx installé), dont les quatre familles de modèles sur LEVIR-CD, U-Net sur Austin, et le refus d'un checkpoint absent.

## Calcul réel sur l'exemple annoté LEVIR-CD (256 × 256)

| Mesure | Valeur |
|---|---:|
| Pixels détectés | 12 315 / 65 536 (18,7912 %) |
| Précision | 93,37 % |
| Rappel | 87,18 % |
| F1 | 90,17 % |
| IoU | 82,09 % |
| Accuracy | 96,17 % |
| TP / FP / FN / TN | 11 498 / 817 / 1 691 / 51 530 |

Ce calcul est effectué uniquement sur une paire annotée de démonstration ; les métriques ne sont pas des scores sur l'ensemble du test.

Sur Austin (tuile T2 de 1024 × 1024), le modèle retourne 70 pixels détectés, soit 0,0067 %, au seuil 0,40. En l'absence d'une vérité terrain complète, aucune métrique de performance n'est calculée. Le faible taux n'établit pas la fiabilité sur Austin ; le changement de domaine et l'harmonisation radiométrique restent à étudier.
