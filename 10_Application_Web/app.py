"""Serveur local UrbanVision AI (FastAPI). Sert le dashboard et ses modèles au même port."""
from pathlib import Path
from io import BytesIO
import base64
import math
import logging

from fastapi import FastAPI, File, Form, UploadFile, HTTPException
from fastapi.staticfiles import StaticFiles
from PIL import Image, ImageOps, UnidentifiedImageError
import numpy as np
from starlette.concurrency import run_in_threadpool
from threading import Semaphore

from inference import catalog, infer, summarize

ROOT = Path(__file__).resolve().parent
FRONTEND = ROOT / "frontend"
ASSETS = FRONTEND / "assets"
MAX_BYTES = 18*1024*1024
MAX_SIDE = 2048
Image.MAX_IMAGE_PIXELS = 2*MAX_SIDE*MAX_SIDE
LOG=logging.getLogger("urbanvision")
SLOT=Semaphore(1)
DEMOS = {
    "levir": {"name":"LEVIR-CD · exemple CNN annoté", "before":"cnn_patch-t1.png",
              "after":"cnn_patch-t2.png","gt":"cnn_patch-gt.png", "gsd":None},
    "austin-zone": {"name":"Austin · zone entière 2018–2022", "before":"austin-2018.jpg",
                    "after":"austin-2022.jpg","gt":None,"gsd":None},
    "austin-forest": {"name":"Austin · tuile T1, forêt","before":"T1_2018.png",
                      "after":"T1_2022.png","gt":None,"gsd":None},
    "austin-urban": {"name":"Austin · tuile T2, lotissement","before":"T2_2018.png",
                     "after":"T2_2022.png","gt":None,"gsd":None},
    "austin-urban-3": {"name":"Austin · tuile T3, lotissement","before":"T3_2018.png",
                       "after":"T3_2022.png","gt":None,"gsd":None},
}
app=FastAPI(title="UrbanVision AI",version="1.0",description="Inférence réelle sur deux images RGB alignées.")


def load_image(data, gray=False):
    try:
        with Image.open(BytesIO(data)) as im:
            if im.format not in ("JPEG","PNG","TIFF","WEBP"):
                raise ValueError("Formats acceptés : PNG, JPG, TIFF, WEBP.")
            im=ImageOps.exif_transpose(im)
            if max(im.size)>MAX_SIDE or min(im.size)<16:
                raise ValueError("Taille d'image autorisée : 16 à 2048 pixels par côté.")
            return np.array(im.convert("L" if gray else "RGB"))
    except (UnidentifiedImageError, OSError, Image.DecompressionBombError) as e:
        raise ValueError("Image invalide ou trop volumineuse.") from e


async def read_upload(upload):
    if upload is None:
        raise ValueError("Image manquante.")
    raw=await upload.read(MAX_BYTES+1)
    if len(raw)>MAX_BYTES:
        raise ValueError("Fichier trop volumineux (max. 18 Mio par image).")
    return raw


def data_url(array):
    im=Image.fromarray(array)
    f=BytesIO()
    im.save(f,format="PNG")
    return "data:image/png;base64,"+base64.b64encode(f.getvalue()).decode("ascii")


def execute(a,b,model_id,threshold,gt,gsd):
    # Un seul calcul lourd à la fois sur un ordinateur de démonstration.
    with SLOT:
        mask,model,t,method,elapsed=infer(a,b,model_id,threshold)
        stats=summarize(mask,gt,gsd)
        overlay=b.copy()
        overlay[mask]=(0.4*b[mask]+0.6*np.array([245,64,57])).astype(np.uint8)
        errors=None
        if gt is not None:
            error_map=np.zeros_like(b)
            error_map[mask&gt]=[57,191,130]
            error_map[mask&~gt]=[245,64,57]
            error_map[~mask&gt]=[251,184,75]
            errors=data_url(error_map)
        return {"model":model["name"],"model_id":model_id,"threshold":t,
                "method":method,"elapsed_ms":elapsed,"width":a.shape[1],"height":a.shape[0],
                "pixel_size_m":gsd,**stats,"mask":data_url(mask.astype(np.uint8)*255),
                "overlay":data_url(overlay),"error_map":errors}


@app.get("/api/models")
def get_models():
    return {"models":catalog(),"source":"Archives du projet · calcul réel à la demande"}


@app.get("/api/demos")
def get_demos():
    return {"demos":[{"id":k,"name":v["name"],"before":"/assets/"+v["before"],
             "after":"/assets/"+v["after"],"has_ground_truth":bool(v["gt"])} for k,v in DEMOS.items()]}


@app.post("/api/predict")
async def predict(model: str=Form(...), threshold: float|None=Form(None),
                  pixel_size_m: float|None=Form(None), demo: str|None=Form(None),
                  before: UploadFile|None=File(None), after: UploadFile|None=File(None),
                  ground_truth: UploadFile|None=File(None)):
    try:
        if pixel_size_m is not None and (not math.isfinite(pixel_size_m) or pixel_size_m<=0 or pixel_size_m>1000):
            raise ValueError("Résolution spatiale : nombre positif en mètres/pixel (≤ 1000).")
        gt=None
        if demo:
            if before is not None or after is not None:
                raise ValueError("Choisissez soit un exemple, soit une paire importée.")
            if demo not in DEMOS:
                raise ValueError("Exemple inconnu.")
            d=DEMOS[demo]
            a,b=[load_image((ASSETS/d[k]).read_bytes()) for k in ("before","after")]
            if d["gt"]:
                gt=load_image((ASSETS/d["gt"]).read_bytes(),gray=True)>127
        else:
            a=load_image(await read_upload(before))
            b=load_image(await read_upload(after))
        if a.shape!=b.shape:
            raise ValueError("Les deux images doivent avoir exactement les mêmes dimensions.")
        if ground_truth is not None:
            g=load_image(await read_upload(ground_truth), gray=True)
            gt=g>0 if g.max()<=1 else g>127
        if gt is not None and gt.shape!=a.shape[:2]:
            raise ValueError("Le masque de vérité terrain doit avoir la taille des images.")
        return await run_in_threadpool(execute,a,b,model,threshold,gt,pixel_size_m)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    except Exception as exc:
        LOG.exception("Inférence échouée : %s",model)
        raise HTTPException(status_code=500,detail="Le modèle n'a pas pu être exécuté. Vérifiez les dépendances et le checkpoint dans le terminal.") from exc
    finally:
        for f in (before,after,ground_truth):
            if f: await f.close()


# Les routes API doivent précéder la route du site.
app.mount("/",StaticFiles(directory=FRONTEND,html=True),name="dashboard")
