"""Inférence des modèles du projet : architecture et poids archivés."""
from functools import lru_cache
from pathlib import Path
import importlib.util
import json
import math
import time

import numpy as np
from scipy.ndimage import label

ROOT = Path(__file__).resolve().parent
MODELS = ROOT / "models"
BASE_CONFIG = json.loads((MODELS / "baseline" / "inference_config.json").read_text(encoding="utf-8"))
CNN_CFG = json.loads((MODELS / "cnn_normalization.json").read_text(encoding="utf-8"))
CNN_THRESHOLD = json.loads((MODELS / "cnn_threshold.json").read_text(encoding="utf-8"))["best_threshold"]
CNN_PATH = MODELS / "weights" / "best_model_seed_42.pth"
UNET_PATH = MODELS / "weights" / "unet_meilleur.pt"
GB_PATH = MODELS / "baseline" / "feature_boosting" / "feature_boosting.joblib"
BASE_MODELS = {
    "baseline_combined": "Optimized Combined Baseline",
    "gradient_boosting": "Multi-scale Feature Gradient Boosting",
    "baseline_original": "Original Baseline",
    "baseline_optimized": "Optimized Baseline",
    "baseline_improved": "Improved Baseline",
    "baseline_illumination": "Illumination Normalized Baseline",
}
LABELS = {
    "baseline_combined": "Baseline combinée optimisée",
    "gradient_boosting": "Multi-scale Gradient Boosting",
    "cnn": "CNN siamois · seed 42",
    "unet": "U-Net siamois · ResNet18 V2",
    "baseline_original": "Baseline originale",
    "baseline_optimized": "Baseline optimisée",
    "baseline_improved": "Baseline améliorée",
    "baseline_illumination": "Baseline normalisation illumination",
}


def installed(*modules):
    return all(importlib.util.find_spec(module) is not None for module in modules)


def catalog():
    results = []
    for mid, name in LABELS.items():
        reason = ""
        if mid in BASE_MODELS:
            cfg = BASE_CONFIG[BASE_MODELS[mid]]
            threshold = cfg["threshold"]
            maximum = 1 if mid == "gradient_boosting" else 255
            if not installed("cv2", "skimage", "joblib", "sklearn"):
                reason = "Installer requirements.txt."
            elif mid == "gradient_boosting" and not GB_PATH.is_file():
                reason = "Poids Gradient Boosting manquants."
        else:
            maximum = 1
            threshold = CNN_THRESHOLD if mid == "cnn" else 0.4
            if mid == "unet" and not UNET_PATH.is_file():
                reason = "Ajouter les vrais poids unet_meilleur.pt (dernier entraînement)."
            elif mid == "cnn" and not CNN_PATH.is_file():
                reason = "Checkpoint CNN manquant."
            elif not installed("torch") or (mid == "unet" and not installed("torchvision")):
                reason = "Installer PyTorch CPU et torchvision (voir README)."
        results.append({"id":mid,"name":name,"available":not reason,"reason":reason,
                        "default_threshold":threshold,"max_threshold":maximum,
                        "min_threshold":0,"step":0.01 if maximum==1 else 1,
                        "unit":"probabilité" if maximum==1 else "différence RGB"})
    return results


def model_config(model_id):
    item = next((m for m in catalog() if m["id"] == model_id), None)
    if item is None:
        raise ValueError("Modèle inconnu.")
    if not item["available"]:
        raise ValueError(item["reason"])
    return item


@lru_cache(maxsize=2)
def load_deep(model_id):
    # Uniquement les poids connus de l'équipe, jamais un fichier soumis par un visiteur.
    import torch
    torch.set_num_threads(min(4, max(1, torch.get_num_threads())))
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if model_id == "cnn":
        from models.siamese_cnn import SiameseCNN
        model = SiameseCNN()
        ck = torch.load(CNN_PATH, map_location="cpu", weights_only=True)
        model.load_state_dict(ck["model_state_dict"], strict=True)
    elif model_id == "unet":
        from models.siamese_unet import SiameseUNet
        model = SiameseUNet(pretrained=False)  # aucun téléchargement ni réentraînement
        ck = torch.load(UNET_PATH, map_location="cpu", weights_only=True)
        # Le script version_2/train.py sauvegarde l'état EMA seul dans meilleur.pt.
        model.load_state_dict(ck, strict=True)
    else:
        raise ValueError("Modèle profond inconnu.")
    return model.to(device).eval(), device


def deep_probability(a, b, model_id):
    import torch
    model, device = load_deep(model_id)
    patch = 256
    mean, std = (CNN_CFG["mean"], CNN_CFG["std"]) if model_id=="cnn" else (
        [0.485, 0.456, 0.406], [0.229, 0.224, 0.225])
    mean, std = np.asarray(mean,np.float32), np.asarray(std,np.float32)
    h,w = a.shape[:2]
    ph,pw = (-h)%patch,(-w)%patch
    ap,bp = [np.pad(x, ((0,ph),(0,pw),(0,0)), mode="edge") for x in (a,b)]
    prediction = np.empty(ap.shape[:2], np.float32)
    with torch.inference_mode():
        for y in range(0, ap.shape[0], patch):
            for x in range(0, ap.shape[1], patch):
                def tensor(img):
                    arr = (img[y:y+patch,x:x+patch].astype(np.float32)/255.0-mean)/std
                    return torch.from_numpy(arr.transpose(2,0,1).copy())[None].to(device)
                logits = model(tensor(ap), tensor(bp))
                probs = torch.sigmoid(logits)[0,0].cpu().numpy()
                prediction[y:y+patch,x:x+patch] = probs
    return prediction[:h,:w]


def infer(a, b, model_id, threshold=None):
    if a.shape != b.shape or a.ndim != 3 or a.shape[2]!=3:
        raise ValueError("Les deux images RGB doivent avoir les mêmes dimensions et être alignées.")
    if min(a.shape[:2])<16:
        raise ValueError("Chaque image doit mesurer au moins 16 × 16 pixels.")
    if a.shape[0]>2048 or a.shape[1]>2048:
        raise ValueError("Taille maximale : 2048 × 2048 pixels. Découpez en tuiles.")
    item = model_config(model_id)
    t = item["default_threshold"] if threshold is None else float(threshold)
    if not math.isfinite(t) or not 0 <= t <= item["max_threshold"]:
        raise ValueError("Seuil hors de l'intervalle autorisé.")
    start = time.perf_counter()
    if model_id in BASE_MODELS:
        from models.baseline.baseline import predict
        mask = predict(a,b,method=BASE_MODELS[model_id],threshold=t)
        method = "Méthode du dépôt, résolution originale"
    else:
        probability = deep_probability(a,b,model_id)
        # CNN final : >= seuil ; U-Net train.py : > seuil.
        mask = probability >= t if model_id=="cnn" else probability > t
        method = "Tuiles 256 × 256, padding bord, sans rééchantillonnage"
    elapsed_ms = round((time.perf_counter()-start)*1000)
    return np.asarray(mask,dtype=bool), item, t, method, elapsed_ms


def summarize(mask, gt=None, pixel_size=None):
    count = int(mask.sum())
    regions = int(label(mask, structure=np.ones((3,3), dtype=np.uint8))[1])
    r = {
        "changed_pixels":count, "total_pixels":int(mask.size),
        "changed_pct":round(count/mask.size*100,4), "regions":regions,
        "surface_m2":round(count*pixel_size**2,3) if pixel_size is not None else None
    }
    if gt is not None:
        tp,fp,fn,tn = map(int,((mask&gt).sum(),(mask&~gt).sum(),(~mask&gt).sum(),(~mask&~gt).sum()))
        ratio = lambda x,y: x/y if y else None
        r["metrics"] = {"tp":tp,"fp":fp,"fn":fn,"tn":tn,
            "precision":ratio(tp,tp+fp),"recall":ratio(tp,tp+fn),
            "f1":ratio(2*tp,2*tp+fp+fn),"iou":ratio(tp,tp+fp+fn),
            "accuracy":ratio(tp+tn,tp+fp+fn+tn)}
    else:
        r["metrics"] = None
    return r
