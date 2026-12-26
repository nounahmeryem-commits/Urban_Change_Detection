"""Extraction de deux cartes Annual NLCD par le service WCS USGS/MRLC.

Le module ne télécharge rien à l'import. Les fonctions sont réutilisables
dans Colab ou dans un autre environnement Python (CPU).
Sources :
https://www.mrlc.gov/data-services-page
https://www.usgs.gov/centers/eros/science/annual-nlcd-land-cover-classification
"""
from datetime import datetime, timezone
from pathlib import Path
from tempfile import TemporaryDirectory
import hashlib
import json
import math
import shutil

import numpy as np

WORKSPACE = "mrlc_Land-Cover-Native_conus_year_data"
COVERAGE = WORKSPACE + ":" + WORKSPACE.removeprefix("mrlc_")
# Serveur USGS et URL publiée dans le catalogue MRLC : même produit.
ENDPOINTS = (
    f"https://dmsdata.cr.usgs.gov/geoserver/{WORKSPACE}/wcs",
    f"https://www.mrlc.gov/geoserver/{WORKSPACE}/wcs",
)
CRS = "EPSG:5070"  # projection Albers équivalente du CONUS, en mètres
RESOLUTION = 30
NODATA_CODE = 250
CLASS_NAMES = {
    11: "Eau", 12: "Glace/neige permanente", 21: "Aménagé - espace ouvert",
    22: "Aménagé - faible intensité", 23: "Aménagé - intensité moyenne",
    24: "Aménagé - forte intensité", 31: "Sol nu",
    41: "Forêt de feuillus", 42: "Forêt de conifères", 43: "Forêt mixte",
    52: "Arbustes", 71: "Herbacées", 81: "Pâturages/foin",
    82: "Cultures", 90: "Zone humide boisée", 95: "Zone humide herbacée",
}
CLASS_COLORS = {
    11: "#466b9f", 12: "#d1def8", 21: "#dec5c5", 22: "#d99282",
    23: "#eb0000", 24: "#ab0000", 31: "#b3ac9f", 41: "#68ab5f",
    42: "#1c5f2c", 43: "#b5c58f", 52: "#ccb879", 71: "#dfdfc2",
    81: "#dcd939", 82: "#ab6c28", 90: "#b8d9eb", 95: "#6c9fb8",
}


def snap_bounds(bounds):
    """Élargir une emprise métrique jusqu'aux bords de pixels NLCD."""
    x0, y0, x1, y1 = map(float, bounds)
    if not all(map(math.isfinite, (x0, y0, x1, y1))) or not (x0 < x1 and y0 < y1):
        raise ValueError("Emprise métrique invalide.")
    return (
        math.floor(x0 / RESOLUTION) * RESOLUTION,
        math.floor(y0 / RESOLUTION) * RESOLUTION,
        math.ceil(x1 / RESOLUTION) * RESOLUTION,
        math.ceil(y1 / RESOLUTION) * RESOLUTION,
    )


def project_bounds(lonlat_bounds):
    """Transformer l'emprise WGS84 puis l'ajuster à la grille native."""
    from rasterio.warp import transform_bounds

    west, south, east, north = map(float, lonlat_bounds)
    if not (-125 <= west < east <= -66 and 24 <= south < north <= 50):
        raise ValueError("Choisir une petite emprise dans les États-Unis contigus.")
    bounds = snap_bounds(transform_bounds(
        "EPSG:4326", CRS, west, south, east, north, densify_pts=21
    ))
    # Éviter de demander par erreur un territoire trop grand au serveur.
    x0, y0, x1, y1 = bounds
    if ((x1 - x0) / RESOLUTION) * ((y1 - y0) / RESOLUTION) > 2_000_000:
        raise ValueError("Emprise trop grande pour cette étude locale.")
    return bounds


def coverage_parameters(year, bounds):
    """Requête WCS 1.0.0, avec date explicite et résolution native."""
    if not isinstance(year, int) or not 1985 <= year <= 2025:
        raise ValueError("Année hors de la série Annual NLCD 1985-2025.")
    return {
        "service": "WCS", "version": "1.0.0", "request": "GetCoverage",
        "coverage": COVERAGE, "CRS": CRS,
        "BBOX": ",".join(str(v) for v in bounds),
        "time": f"{year}-01-01T00:00:00.000Z",
        "format": "image/geotiff", "resx": RESOLUTION, "resy": RESOLUTION,
    }


def valid_pixels(values, raster_valid):
    """Combiner le masque raster et le code NoData officiel (250)."""
    if values.ndim != 2 or values.shape != raster_valid.shape:
        raise ValueError("Dimensions du raster ou du masque incompatibles.")
    if values.dtype.kind not in "iu":
        raise ValueError("Land Cover doit contenir des classes entières.")
    valid = np.asarray(raster_valid, dtype=bool) & (values != NODATA_CODE)
    unknown = sorted(set(map(int, np.unique(values[valid]))) - set(CLASS_NAMES))
    if unknown:
        raise ValueError(f"Codes NLCD inconnus : {unknown}")
    if not valid.any():
        raise ValueError("Aucun pixel NLCD valide.")
    return valid


def read_land_cover(path):
    """Lire les codes, les pixels valides et les métadonnées réelles du TIFF."""
    import rasterio

    with rasterio.open(path) as src:
        if src.driver != "GTiff" or src.count != 1:
            raise ValueError("Le serveur doit fournir un GeoTIFF à une bande.")
        if src.crs is None or src.crs.to_epsg() != 5070:
            raise ValueError(f"Projection inattendue : {src.crs}")
        values = src.read(1)
        valid = valid_pixels(values, src.read_masks(1) > 0)
        tr = src.transform
        if not np.allclose([tr.a, tr.b, tr.d, tr.e], [30, 0, 0, -30],
                           rtol=0, atol=0.001):
            raise ValueError(f"Grille non conforme à la résolution 30 m : {tr}")
        meta = {
            "crs": src.crs.to_string(), "shape": list(values.shape),
            "transform": list(tr)[:6], "bounds": list(src.bounds),
            "resolution_m": list(src.res), "dtype": str(values.dtype),
            "nodata": None if src.nodata is None else float(src.nodata),
            "valid_pixels": int(valid.sum()),
            "nodata_pixels": int(valid.size - valid.sum()),
            "classes": sorted(map(int, np.unique(values[valid]))),
        }
    return values, valid, meta


def check_pair(first, second, bounds):
    """Interdire toute comparaison de grilles ou d'emprises différentes."""
    a, va, ma = first
    b, vb, mb = second
    expected_shape = (
        int((bounds[3] - bounds[1]) / RESOLUTION),
        int((bounds[2] - bounds[0]) / RESOLUTION),
    )
    for m in (ma, mb):
        if tuple(m["shape"]) != expected_shape:
            raise ValueError(f"Dimensions WCS inattendues : {m['shape']}")
        if not np.allclose(m["bounds"], bounds, rtol=0, atol=0.01):
            raise ValueError("L'emprise reçue ne correspond pas à l'emprise demandée.")
    if ma["crs"] != mb["crs"] or a.shape != b.shape:
        raise ValueError("Projections ou dimensions différentes.")
    if not np.allclose(ma["transform"], mb["transform"], rtol=0, atol=0.001):
        raise ValueError("Grilles non alignées : aucun rééchantillonnage automatique.")
    common = va & vb
    if not common.any():
        raise ValueError("Aucun pixel valide commun.")
    # Sur cette zone et cette période, deux cartes identiques demandent
    # une vérification de la dimension temporelle avant toute conclusion.
    return common, int(np.count_nonzero((a != b) & common))


def sha256_file(path):
    with Path(path).open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def download_coverage(session, endpoint, year, bounds, destination):
    """Télécharger une petite emprise ; rejeter HTML/XML et TIFF incomplets."""
    params = coverage_parameters(year, bounds)
    with session.get(endpoint, params=params, timeout=(15, 90), stream=True) as response:
        response.raise_for_status()
        content_type = response.headers.get("Content-Type", "")
        if "tiff" not in content_type.lower() and "octet-stream" not in content_type.lower():
            raise ValueError(f"Réponse non GeoTIFF : {content_type}. {response.text[:400]}")
        # Le fichier est placé dans un dossier temporaire local, pas dans Drive.
        total = 0
        with Path(destination).open("wb") as out:
            for chunk in response.iter_content(chunk_size=65536):
                total += len(chunk)
                if total > 30_000_000:
                    raise ValueError("Réponse WCS anormalement volumineuse.")
                out.write(chunk)
        with Path(destination).open("rb") as stream:
            if stream.read(4) not in (b"II*\x00", b"MM\x00*", b"II+\x00", b"MM\x00+"):
                raise ValueError("Le fichier reçu n'est pas un TIFF.")
        return {"request_url": response.url, "parameters": params,
                "content_type": content_type, "bytes": total,
                "retrieved_utc": datetime.now(timezone.utc).isoformat()}


def extract_pair(output_dir, lonlat_bounds, years=(2011, 2021)):
    """Obtenir et valider la paire ; ne jamais écraser des données existantes.

    Le manifeste JSON est écrit en dernier. S'il existe, les empreintes des
    fichiers et leurs grilles sont revérifiées avant réutilisation.
    """
    import requests

    years = tuple(years)
    if len(years) != 2 or years[0] >= years[1]:
        raise ValueError("Deux années distinctes et croissantes sont requises.")
    bounds = project_bounds(lonlat_bounds)
    for year in years:
        coverage_parameters(year, bounds)
    output_dir = Path(output_dir)
    manifest = output_dir / "metadata.json"
    filenames = [f"nlcd_land_cover_{year}.tif" for year in years]
    if manifest.exists():
        saved = json.loads(manifest.read_text(encoding="utf-8"))
        if (saved.get("years") != list(years)
                or saved.get("bounds_wgs84") != list(lonlat_bounds)
                or saved.get("bounds_epsg5070") != list(bounds)
                or saved.get("coverage") != COVERAGE):
            raise ValueError("Configuration différente : choisir un autre dossier.")
        for name in filenames:
            path = output_dir / name
            if not path.is_file() or sha256_file(path) != saved["files"][name]["sha256"]:
                raise ValueError(f"Fichier manquant ou modifié : {name}")
        check_pair(*(read_land_cover(output_dir / n) for n in filenames), bounds)
        print("Paire déjà extraite : empreintes et grilles contrôlées.")
        return saved
    if output_dir.exists() and any(output_dir.iterdir()):
        raise FileExistsError("Dossier incomplet/non vide : vérifier avant de relancer.")

    errors = []
    with TemporaryDirectory(prefix="nlcd_") as temporary:
        temporary = Path(temporary)
        with requests.Session() as session:
            # Si un serveur échoue, demander LES DEUX dates à l'autre serveur.
            for endpoint in ENDPOINTS:
                try:
                    entries = {}
                    rasters = []
                    for year, name in zip(years, filenames):
                        print(f"Extraction {year} — {endpoint}", flush=True)
                        target = temporary / name
                        request = download_coverage(session, endpoint, year, bounds, target)
                        raster = read_land_cover(target)
                        rasters.append(raster)
                        entries[name] = {
                            "year": year, **request, **raster[2],
                            "sha256": sha256_file(target),
                        }
                        print(f"  GeoTIFF contrôlé : {raster[2]['shape']}", flush=True)
                    common, changed = check_pair(*rasters, bounds)
                    if changed == 0:
                        raise ValueError(
                            "Cartes identiques sur tous les pixels valides communs. "
                            "Vérifier la sélection temporelle WCS avant l'analyse."
                        )
                    break
                except (requests.RequestException, ValueError, OSError) as exc:
                    errors.append(f"{endpoint}: {exc}")
                    print(f"Extraction non validée : {exc}", flush=True)
            else:
                raise RuntimeError("Aucune paire validée.\n" + "\n".join(errors))
        result = {
            "product": "Annual NLCD CONUS Land Cover",
            "collection": "version servie par WCS à la date de récupération (non épinglée)",
            "catalogue": "https://www.mrlc.gov/data-services-page",
            "endpoint": endpoint, "coverage": COVERAGE, "wcs_version": "1.0.0",
            "years": list(years), "bounds_wgs84": list(lonlat_bounds),
            "bounds_epsg5070": list(bounds), "resolution_m": RESOLUTION,
            "pixel_area_m2": RESOLUTION ** 2,
            "nodata_policy": "masque GeoTIFF et exclusion du code 250",
            "common_valid_pixels": int(common.sum()),
            "different_class_pixels": changed, "files": entries,
            "study_note": "Analyse contextuelle indépendante; correspondance LEVIR-CD non établie.",
        }
        # Tous les contrôles précèdent la copie. Le manifeste marque la fin.
        output_dir.mkdir(parents=True, exist_ok=True)
        if any(output_dir.iterdir()):
            raise FileExistsError("Le dossier a été modifié pendant l'extraction.")
        for name in filenames:
            shutil.copyfile(temporary / name, output_dir / name)
            if sha256_file(output_dir / name) != entries[name]["sha256"]:
                raise IOError(f"Copie Drive non conforme : {name}")
        with manifest.open("x", encoding="utf-8") as out:
            json.dump(result, out, ensure_ascii=False, indent=2, allow_nan=False)
        print("Extraction WCS terminée : les deux GeoTIFF et le manifeste sont sauvegardés.")
        return result
