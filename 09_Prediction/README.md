# Prédiction du potentiel d’aménagement (Austin)

Classe les cases de 30 m non aménagées selon leur potentiel vers 2032 (NLCD + relief 3DEP, Gradient Boosting).

```bash
pip install -r requirements.txt
python prediction.py
```

Internet requis, pas de GPU.

## Test 2010 → 2018

| Modèle | AUC | Précision moyenne | Top |
|---|---|---|---|
| Règle de proximité | 0,712 | 0,161 | 22,0 % |
| Gradient Boosting + relief | 0,784 | 0,318 | 34,5 % |

Estimation relative : zonage, permis et prix ne sont pas pris en compte.
