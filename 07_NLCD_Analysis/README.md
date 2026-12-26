# 07 - NLCD Analysis

## Objectif

Analyser les changements d'occupation des sols afin
d'illustrer le contexte territorial de la detection
des changements urbains.

## Donnees

- Produit : Annual NLCD CONUS Land Cover.
- Source : USGS / MRLC.
- Zone etudiee : nord d'Austin, Texas.
- Annees comparees : 2011 et 2021.
- Resolution spatiale : 30 metres.
- Projection : EPSG:5070.
- Surface nominale d'un pixel : 900 m2.

## Organisation

- 01_nlcd_extraction.ipynb : extraction des donnees.
- 02_nlcd_analysis.ipynb : analyse de l'occupation des sols.
- nlcd_extraction.py : script d'extraction.
- nlcd_results.csv : resultats statistiques.
- data/north_austin_2011_2021/metadata.json : provenance,
  parametres de requete et empreintes SHA256.

## Resultats

- Pixels valides communs : 189280.
- Pixels ayant change de classe : 25305.
- Proportion de changement de classe : environ 13.37 %.

Ce pourcentage represente les changements de classes
d'occupation des sols, pas uniquement l'urbanisation.

## Reproductibilite

Executer le notebook d'extraction avant le notebook d'analyse.
Les rasters ne sont pas inclus dans le depot public.
Les requetes et empreintes sont conservees dans metadata.json.

La version des donnees servies par WCS n'est pas epinglee.
Une nouvelle extraction peut donc produire des fichiers differents.

## Limites

Cette analyse est independante de LEVIR-CD.
Elle ne constitue pas une validation des predictions du modele
de detection des changements de batiments.

## Source

https://www.mrlc.gov/data-services-page
