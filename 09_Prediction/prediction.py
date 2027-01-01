"""Potentiel d'aménagement vers 2032 (sud-est d'Austin) : NLCD + relief, Gradient Boosting."""
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import planetary_computer
import pystac_client
import rasterio
import requests
from matplotlib.colors import ListedColormap
from matplotlib.patches import Patch
from pyproj import Transformer
from rasterio.enums import Resampling
from rasterio.io import MemoryFile
from rasterio.vrt import WarpedVRT
from scipy.ndimage import distance_transform_edt, uniform_filter
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.metrics import average_precision_score, roc_auc_score

URL = "https://www.mrlc.gov/geoserver/mrlc_Land-Cover-Native_conus_year_data/wcs"
COUCHE = "mrlc_Land-Cover-Native_conus_year_data:Land-Cover-Native_conus_year_data"
X0, Y0, PIX = -2415585.0, 164805.0, 30.0
ZONE = [-97.85, 30.05, -97.60, 30.25]             # région d'apprentissage
BBOX = [-97.725, 30.150, -97.710, 30.165]         # zone d'étude

to_5070 = Transformer.from_crs("EPSG:4326", "EPSG:5070", always_xy=True)
xmin, ymin, xmax, ymax = to_5070.transform_bounds(*ZONE)
xmin = X0 + np.floor((xmin - X0) / PIX) * PIX
xmax = X0 + np.ceil((xmax - X0) / PIX) * PIX
ymin = Y0 + np.floor((ymin - Y0) / PIX) * PIX
ymax = Y0 + np.ceil((ymax - Y0) / PIX) * PIX


def carte_nlcd(annee):
    r = requests.get(URL, timeout=120, params={
        "service": "WCS", "version": "1.0.0", "request": "GetCoverage",
        "coverage": COUCHE, "crs": "EPSG:5070", "format": "GeoTIFF",
        "bbox": f"{xmin},{ymin},{xmax},{ymax}",
        "width": int(round((xmax - xmin) / PIX)), "height": int(round((ymax - ymin) / PIX)),
        "time": f"{annee}-01-01T00:00:00.000Z"})
    assert r.content[:2] in (b"II", b"MM"), r.text[:300]
    with MemoryFile(r.content) as mf, mf.open() as src:
        return src.read(1), src.transform


cartes, tr = {}, None
for a in (1986, 1994, 2002, 2010, 2016, 2018, 2024):
    cartes[a], tr = carte_nlcd(a)

# Relief (USGS 3DEP)
h, w = cartes[2002].shape
altitude = np.full((h, w), np.nan, np.float32)
catalogue = pystac_client.Client.open("https://planetarycomputer.microsoft.com/api/stac/v1",
                                      modifier=planetary_computer.sign_inplace)
for it in catalogue.search(collections=["3dep-seamless"], bbox=ZONE).items():
    with rasterio.open(it.assets["data"].href) as src:
        with WarpedVRT(src, crs="EPSG:5070", transform=tr, width=w, height=h,
                       resampling=Resampling.bilinear, nodata=np.nan, dtype="float32") as vrt:
            m = vrt.read(1)
    altitude = np.where(np.isnan(altitude), m, altitude)
gy, gx = np.gradient(altitude, 30)
pente = np.degrees(np.arctan(np.hypot(gx, gy)))


def construit(c):
    return np.isin(c, [21, 22, 23, 24])


def libre_de(c):
    return ~construit(c) & ~np.isin(c, [0, 11])


def variables(annee, annee_ancienne):
    carte, ancienne = cartes[annee], cartes[annee_ancienne]
    am, libre = construit(carte), libre_de(carte)
    recent = (am & ~construit(ancienne)).astype(float)
    lig, col = np.indices(carte.shape)
    x = tr.c + (col + 0.5) * tr.a
    y = tr.f + (lig + 0.5) * tr.e
    cx, cy = to_5070.transform(-97.7431, 30.2672)          # centre d'Austin
    v = {"classe": carte,
         "distance_amenage": distance_transform_edt(~am) * 30,
         "distance_centre": np.hypot(x - cx, y - cy),
         "distance_eau": distance_transform_edt(carte != 11) * 30}
    for t in (5, 15, 35):
        v[f"amenage_{t}"] = uniform_filter(am.astype(float), t)
        v[f"recent_{t}"] = uniform_filter(recent, t)
    v["altitude"], v["pente"] = altitude, pente
    return pd.DataFrame({k: a[libre] for k, a in v.items()})


def jeu(debut, fin):
    return variables(debut, debut - 8), construit(cartes[fin])[libre_de(cartes[debut])].astype(int)


def nouveau_modele():
    return HistGradientBoostingClassifier(learning_rate=0.05, max_iter=200,
                                          min_samples_leaf=200, random_state=42)


# Test : apprentissage 1994-2002 et 2002-2010, évaluation 2010-2018
Xa, ya = jeu(1994, 2002)
Xv, yv = jeu(2002, 2010)
Xt, yt = jeu(2010, 2018)
m = nouveau_modele().fit(pd.concat([Xa, Xv]), np.concatenate([ya, yv]))
p = m.predict_proba(Xt)[:, 1]
top = np.argsort(-p)[: int(yt.sum())]
print(f"AUC {roc_auc_score(yt, p):.3f} | précision moyenne {average_precision_score(yt, p):.3f} "
      f"| top {100 * yt[top].mean():.1f} %")

# Carte vers 2032 : apprentissage sur les trois périodes, application à 2024
m = nouveau_modele().fit(pd.concat([Xa, Xv, Xt]), np.concatenate([ya, yv, yt]))
p = m.predict_proba(variables(2024, 2016))[:, 1]
s_moyen, s_eleve = np.quantile(p, [0.70, 0.90])
potentiel = np.zeros((h, w), np.uint8)
potentiel[libre_de(cartes[2024])] = 1 + (p >= s_moyen).astype(int) + (p >= s_eleve).astype(int)

x1, y1, x2, y2 = to_5070.transform_bounds(*BBOX)
c0, c1 = int((x1 - tr.c) / tr.a), int(np.ceil((x2 - tr.c) / tr.a))
l0, l1 = int((tr.f - y2) / -tr.e), int(np.ceil((tr.f - y1) / -tr.e))
etude = potentiel[l0:l1, c0:c1]
print("Cases non aménagées :", int((etude > 0).sum()), "sur", etude.size)

couleurs = ListedColormap(["#999999", "#e8f0d8", "#ffcc66", "#d7301f"])
legende = [Patch(color=couleurs(i), label=n)
           for i, n in enumerate(["Aménagé ou eau", "Faible", "Moyen", "Élevé"])]
for nom, carte in [("potentiel", potentiel), ("potentiel_zone_etude", etude)]:
    n = [int((carte == i).sum()) for i in (1, 2, 3)]
    print(nom, "faible, moyen, élevé (ha) :", [round(x * 0.09, 1) for x in n])
    plt.figure(figsize=(9, 8))
    plt.imshow(carte, cmap=couleurs, vmin=0, vmax=3)
    plt.legend(handles=legende, bbox_to_anchor=(1.02, 1), loc="upper left")
    plt.title("Potentiel relatif d’aménagement vers 2032")
    plt.axis("off")
    plt.savefig(f"{nom}.png", dpi=150, bbox_inches="tight")
    plt.close()
    np.save(f"{nom}.npy", carte)
