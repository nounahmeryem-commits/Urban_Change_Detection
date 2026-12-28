"""Comparaison des quatre pertes — protocole V2, membre 4.

Réutilise le Siamese U-Net et le Dataset du membre 3 (version_2).
Les expérimentations V1 ne sont jamais modifiées.
"""

import csv
import hashlib
import importlib.util
import json
import os
import random
import sys
import time
from pathlib import Path

from protocol_compat import source_sha256, protocols_compatible

import numpy as np
from PIL import Image
import torch
from torch.utils.data import DataLoader
from torch.optim.swa_utils import AveragedModel, get_ema_multi_avg_fn

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent.parent
MODEL_DIR = HERE / "unet_dependencies"
RUNS = HERE / "runs"
CSV_PATH = HERE / "comparison_results_v2.csv"
FILES = {
    "model": MODEL_DIR / "model.py",
    "train": MODEL_DIR / "train.py",
    "losses": HERE.parent / "losses.py",
}
LOSS_NAMES = ("bce", "weighted_bce", "dice", "bce_dice")
SPLIT_COUNTS = {"train": 445, "val": 64, "test": 128}
SEED = 42
MAX_EPOCHS = 50
PATIENCE = 10
MIN_DELTA = 0.001
LR = 1e-4
WEIGHT_DECAY = 1e-4
SCENE_BATCH = 2  # 2 scènes x 4 crops = 8 patches
VAL_BATCH = 2
WORKERS = 2
SMOOTH = 1.0
BCE_WEIGHT = 0.5
THRESHOLDS = (0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8)
METRICS = ("accuracy", "balanced_accuracy", "precision", "recall",
           "specificity", "f1", "iou", "tp", "tn", "fp", "fn")
FIELDS = [
    "run_id", "model", "loss", "status", "seed", "scene_batch", "patch_batch",
    "max_epochs", "patience", "min_delta", "epochs_completed", "best_epoch",
    "stop_reason", "pos_weight", "bce_weight", "dice_smooth",
    "threshold", "train_time_seconds", "checkpoint_path", "dataset_sha256",
    "model_sha256", "train_sha256", "val_loss",
] + [f"{split}_{m}" for split in ("val", "test") for m in METRICS]


def load_module(name, path):
    """Charge exactement le fichier demandé, même si une V1 est présente."""
    if not path.is_file() or not path.stat().st_size:
        raise FileNotFoundError(f"Fichier absent ou vide : {path}")
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


# train.py du membre 3 importe 'model' ; on charge donc d'abord la V2.
sys.dont_write_bytecode = True
model_module = load_module("model", FILES["model"])
train_module = load_module("urban_member3_train_v2", FILES["train"])
loss_module = load_module("urban_losses_v2", FILES["losses"])


def sha256_file(path):
    hash_ = hashlib.sha256()
    with path.open("rb") as source:
        for block in iter(lambda: source.read(1024 * 1024), b""):
            hash_.update(block)
    return hash_.hexdigest()


def atomic_json(path, data):
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(data, indent=2, allow_nan=False), encoding="utf-8")
    os.replace(tmp, path)


def atomic_save(path, data):
    tmp = path.with_suffix(path.suffix + ".tmp")
    torch.save(data, tmp)
    os.replace(tmp, path)


def seed_everything(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True


def metrics_from_counts(tp, tn, fp, fn):
    """Métriques globales sur l'ensemble du split, classe positive = changement."""
    recall = tp / max(tp + fn, 1)
    specificity = tn / max(tn + fp, 1)
    return {
        "accuracy": (tp + tn) / max(tp + tn + fp + fn, 1),
        "balanced_accuracy": (recall + specificity) / 2,
        "precision": tp / max(tp + fp, 1),
        "recall": recall,
        "specificity": specificity,
        "f1": 2 * tp / max(2 * tp + fp + fn, 1),
        "iou": tp / max(tp + fp + fn, 1),
        "tp": int(tp), "tn": int(tn), "fp": int(fp), "fn": int(fn),
    }


class EarlyStopping:
    """Arrêt après patience époques sans amélioration supérieure à min_delta.

    Le checkpoint de score maximal est géré séparément : une petite
    amélioration réelle peut être sauvegardée même si elle ne reset pas l'arrêt.
    """
    def __init__(self, patience=PATIENCE, min_delta=MIN_DELTA):
        if patience < 1 or min_delta < 0:
            raise ValueError("Paramètres d'Early Stopping invalides.")
        self.patience = patience
        self.min_delta = min_delta
        self.reference = None
        self.wait = 0

    def step(self, score):
        score = float(score)
        if not np.isfinite(score):
            raise ValueError("F1 non fini.")
        if self.reference is None or score > self.reference + self.min_delta:
            self.reference, self.wait = score, 0
        else:
            self.wait += 1
        return self.wait >= self.patience

    def state_dict(self):
        return {"reference": self.reference, "wait": self.wait}

    def load_state_dict(self, state):
        self.reference = state["reference"]
        self.wait = state["wait"]


def run_cpu_tests():
    """Contrôles indépendants, sans GPU, sans téléchargement."""
    m = metrics_from_counts(tp=370, tn=9534, fp=46, fn=50)
    assert abs(m["accuracy"] - 0.9904) < 1e-12
    assert abs(m["f1"] - 740 / 836) < 1e-12
    assert abs(m["iou"] - 370 / 466) < 1e-12
    assert abs(m["balanced_accuracy"] - (370 / 420 + 9534 / 9580) / 2) < 1e-12
    m = metrics_from_counts(tp=0, tn=9580, fp=0, fn=420)
    assert m["accuracy"] == 0.958 and m["f1"] == 0 and m["balanced_accuracy"] == 0.5

    stop = EarlyStopping(patience=3, min_delta=0.001)
    assert not stop.step(0.70)
    assert not stop.step(0.7005)
    assert not stop.step(0.72) and stop.wait == 0
    assert not stop.step(0.719)
    assert not stop.step(0.72)
    state = stop.state_dict()
    restored = EarlyStopping(patience=3, min_delta=0.001)
    restored.load_state_dict(state)
    assert restored.step(0.7205)

    seed_everything(SEED)
    model = model_module.SiameseUNet(pretrained=False).eval()
    a, b = torch.rand(1, 3, 64, 64), torch.rand(1, 3, 64, 64)
    with torch.no_grad():
        logits = model(a, b)
    mask = torch.randint(0, 2, logits.shape).float()
    assert logits.shape == (1, 1, 64, 64)
    for name in LOSS_NAMES:
        # Poids artificiel uniquement pour le test, jamais pour l'entraînement.
        criterion = loss_module.build_loss(name, pos_weight=2.0,
                                         smooth=SMOOTH, bce_weight=BCE_WEIGHT)
        trial = logits.detach().clone().requires_grad_(True)
        loss = criterion(trial, mask)
        loss.backward()
        assert torch.isfinite(loss).item()
        assert trial.grad is not None and torch.isfinite(trial.grad).all().item()
        print(name, ": calcul et gradients OK")
    print("Tests CPU : métriques, Early Stopping, reprise et compatibilité OK.")


def audit_dataset(data):
    """Vérifie la séparation et les triplets LEVIR-CD originaux.

    Détecte les paires A/B strictement identiques en octets entre splits.
    Ce contrôle ne prouve pas l'absence de recouvrement géographique.
    """
    data = Path(data).resolve()
    all_pairs = {}
    cross_split = []
    digest = hashlib.sha256()
    counts = {}

    for split, expected in SPLIT_COUNTS.items():
        names = {}
        for folder in ("A", "B", "label"):
            path = data / split / folder
            if not path.is_dir():
                raise FileNotFoundError(path)
            names[folder] = {p.name for p in path.glob("*.png") if p.is_file()}
        if not (names["A"] == names["B"] == names["label"]):
            raise ValueError(f"Triplets incomplets dans {split}")
        if len(names["A"]) != expected:
            raise ValueError(f"{split} : {len(names['A'])} images, {expected} attendues.")
        counts[split] = expected
        for name in sorted(names["A"]):
            hashes = []
            for folder in ("A", "B", "label"):
                path = data / split / folder / name
                h = sha256_file(path)
                digest.update(f"{split}/{folder}/{name}:{h}\n".encode())
                hashes.append(h)
            # Vérifie aussi une paire éventuellement inversée entre dates.
            key = tuple(sorted(hashes[:2]))
            previous = all_pairs.get(key)
            if previous is not None and previous[0] != split:
                cross_split.append((previous, (split, name)))
            all_pairs.setdefault(key, (split, name))
        print(f"{split} : {expected} triplets complets.")

    if cross_split:
        raise ValueError(f"Paires identiques entre ensembles : {cross_split[:5]}")
    return {"counts": counts, "dataset_sha256": digest.hexdigest(),
            "exact_cross_split_pairs": 0}


def count_sampled_pixels(mask, rng, draws, crop):
    """Reproduit la règle de choix des crops du Dataset V2 sur les masques.

    Tirage uniforme, sauf 50 % des tirages qui visent un pixel positif
    lorsqu'un changement existe dans la scène. Les flips/rotations
    ne modifient pas les comptes de pixels.
    """
    h, w = mask.shape
    if h < crop or w < crop:
        raise ValueError("Masque plus petit que le crop")
    ys, xs = np.nonzero(mask)
    pos = 0
    for _ in range(draws):
        y = rng.randint(0, h - crop)
        x = rng.randint(0, w - crop)
        if rng.random() < 0.5 and len(ys):
            i = rng.randrange(len(ys))
            y = min(max(int(ys[i]) - rng.randrange(crop), 0), h - crop)
            x = min(max(int(xs[i]) - rng.randrange(crop), 0), w - crop)
        pos += int(np.count_nonzero(mask[y:y+crop, x:x+crop]))
    return pos, draws * crop * crop


def estimate_pos_weight(data, sweeps=10):
    """Estimation Monte Carlo sur train uniquement, sans charger les images RGB."""
    if not isinstance(sweeps, int) or sweeps < 1:
        raise ValueError("sweeps doit être positif")
    rng = random.Random(SEED)
    paths = sorted((Path(data) / "train" / "label").glob("*.png"))
    if len(paths) != SPLIT_COUNTS["train"]:
        raise ValueError("Nombre de masques train inattendu.")
    pos_total = pixel_total = raw_pos = raw_total = 0
    crop = int(train_module.CROP)
    draws = int(train_module.CROPS_PAR_IMAGE) * sweeps
    for path in paths:
        with Image.open(path) as image:
            mask = np.asarray(image.convert("L")) > 127
        if mask.shape != (1024, 1024):
            raise ValueError(f"Dimensions originales inattendues : {path}")
        raw_pos += int(mask.sum())
        raw_total += mask.size
        pos, total = count_sampled_pixels(mask, rng, draws, crop)
        pos_total += pos
        pixel_total += total
    if pos_total == 0 or pos_total == pixel_total:
        raise ValueError("Distribution des classes invalide.")
    return {
        "sampling_seed": SEED, "sweeps": sweeps, "sampled_crops": len(paths) * draws,
        "raw_positive_fraction": raw_pos / raw_total,
        "sampled_positive_fraction": pos_total / pixel_total,
        "pos_weight": (pixel_total - pos_total) / pos_total,
        "sampled_positive_pixels": pos_total,
        "sampled_negative_pixels": pixel_total - pos_total,
    }


def prepare_data(data):
    """Audit CPU et adaptation du poids à l'échantillonnage V2.

    À refaire après reconnexion pour vérifier que le dataset est identique.
    Les résultats et checkpoints V1 ne sont pas touchés.
    """
    data = Path(data).resolve()
    audit = audit_dataset(data)
    audit["sampling"] = estimate_pos_weight(data)
    audit["train_sha256"] = source_sha256(FILES["train"])
    path = HERE / "data_audit.json"
    if path.exists():
        old = json.loads(path.read_text(encoding="utf-8"))
        if old != audit:
            raise RuntimeError("Le dataset ou l'échantillonnage diffère de l'audit V2 existant.")
    else:
        atomic_json(path, audit)
    print(json.dumps(audit, indent=2))
    return {"path": data, "audit": audit}


def dataset(prepared, split):
    return train_module.LEVIRDataset(
        root=prepared["path"], split=split, train=(split == "train"),
        jitter=(split == "train")
    )


def loader(data, training=False, seed=SEED, scene_batch=SCENE_BATCH):
    generator = torch.Generator().manual_seed(seed)
    return DataLoader(
        data, batch_size=scene_batch if training else VAL_BATCH,
        shuffle=training, num_workers=WORKERS, drop_last=training,
        pin_memory=True, generator=generator
    )


def require_gpu():
    if not torch.cuda.is_available():
        raise RuntimeError("Active le GPU uniquement pour le pilot et l'entraînement.")
    return torch.device("cuda")


def criterion_for(name, prepared, device):
    if name not in LOSS_NAMES:
        raise ValueError(f"Perte inconnue : {name}")
    return loss_module.build_loss(
        name, pos_weight=prepared["audit"]["sampling"]["pos_weight"],
        smooth=SMOOTH, bce_weight=BCE_WEIGHT
    ).to(device)


def train_epoch(model, ema, batches, criterion, optimizer, scaler, device, limit=None):
    model.train()
    total_loss = seen = 0
    for i, (a, b, mask) in enumerate(batches):
        # Même règle que le membre 3 : 4 crops par scène, aplatis dans le batch.
        a, b, mask = (z.flatten(0, 1).to(device, non_blocking=True)
                      for z in (a, b, mask))
        optimizer.zero_grad(set_to_none=True)
        with torch.autocast("cuda", dtype=torch.float16):
            logits = model(a, b)
        loss = criterion(logits.float(), mask.float())
        if not torch.isfinite(loss).item():
            raise RuntimeError("Perte d'entraînement non finie.")
        scaler.scale(loss).backward()
        scaler.unscale_(optimizer)
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        old_scale = scaler.get_scale()
        scaler.step(optimizer)
        scaler.update()
        if scaler.get_scale() >= old_scale:
            ema.update_parameters(model)
        total_loss += loss.item() * a.size(0)
        seen += a.size(0)
        if limit is not None and i + 1 >= limit:
            break
    return total_loss / seen


@torch.no_grad()
def evaluate(model, batches, device, thresholds=THRESHOLDS, criterion=None, limit=None):
    model.eval()
    counts = {t: torch.zeros(4, dtype=torch.int64, device=device) for t in thresholds}
    loss_sum = seen = 0
    for i, (a, b, mask) in enumerate(batches):
        a, b, mask = (z.to(device, non_blocking=True) for z in (a, b, mask))
        with torch.autocast("cuda", dtype=torch.float16):
            logits = model(a, b)
        logits = logits.float()
        if criterion is not None:
            val_loss = criterion(logits, mask.float())
            if not torch.isfinite(val_loss).item():
                raise RuntimeError("Perte de validation non finie.")
            loss_sum += val_loss.item() * a.size(0)
        seen += a.size(0)
        prob = torch.sigmoid(logits)
        target = mask > 0.5
        for t in thresholds:
            pred = prob > t
            counts[t] += torch.stack(((pred & target).sum(),
                                      (~pred & ~target).sum(),
                                      (pred & ~target).sum(),
                                      (~pred & target).sum()))
        if limit is not None and i + 1 >= limit:
            break
    return {t: metrics_from_counts(*c.cpu().tolist()) for t, c in counts.items()}, (
        loss_sum / seen if criterion is not None else None)


def pick_threshold(metrics):
    # Même grille de seuils et même règle pour chacune des quatre pertes.
    return max(metrics, key=lambda t: (metrics[t]["f1"], -abs(t - 0.5), -t))


def new_optimizer(model):
    return torch.optim.AdamW(model.parameters(), lr=LR, weight_decay=WEIGHT_DECAY)


def new_ema(model):
    return AveragedModel(model, multi_avg_fn=get_ema_multi_avg_fn(0.99), use_buffers=True)


def pilot(prepared, scene_batch=SCENE_BATCH, train_batches=10, val_batches=4):
    """Test court sans modification du CSV ni sauvegarde de poids."""
    device = require_gpu()
    if scene_batch < 1 or min(train_batches, val_batches) < 1:
        raise ValueError("Paramètres de pilot invalides")
    seed_everything(SEED)
    train = loader(dataset(prepared, "train"), True, scene_batch=scene_batch)
    val = loader(dataset(prepared, "val"))
    model = model_module.SiameseUNet(pretrained=False).to(device)
    ema = new_ema(model)
    opt = new_optimizer(model)
    scaler = torch.amp.GradScaler("cuda")
    criterion = criterion_for("bce", prepared, device)
    torch.cuda.reset_peak_memory_stats()
    torch.cuda.synchronize()
    start = time.perf_counter()
    train_epoch(model, ema, train, criterion, opt, scaler, device, train_batches)
    torch.cuda.synchronize()
    train_time = time.perf_counter() - start
    start = time.perf_counter()
    evaluate(ema.module, val, device, criterion=criterion, limit=val_batches)
    torch.cuda.synchronize()
    val_time = time.perf_counter() - start
    estimate = train_time * len(train) / min(train_batches, len(train)) + (
        val_time * len(val) / min(val_batches, len(val)))
    print(f"GPU : {torch.cuda.get_device_name(0)}")
    print(f"Scènes/batch : {scene_batch} ; patches/batch : {scene_batch * train_module.CROPS_PAR_IMAGE}")
    print(f"Durée estimée/époque : {estimate/60:.2f} min")
    print(f"Mémoire GPU max : {torch.cuda.max_memory_allocated()/2**30:.2f} Gio")
    return estimate


def protocol(prepared, scene_batch=SCENE_BATCH):
    if not isinstance(scene_batch, int) or scene_batch < 1:
        raise ValueError("scene_batch invalide")
    return {
        "model": "siamese_unet_v2", "max_epochs": MAX_EPOCHS, "patience": PATIENCE,
        "min_delta": MIN_DELTA, "seed": SEED, "scene_batch": scene_batch,
        "crop_batch": scene_batch * int(train_module.CROPS_PAR_IMAGE),
        "val_batch": VAL_BATCH, "workers": WORKERS, "lr": LR,
        "weight_decay": WEIGHT_DECAY, "scheduler": "cosine",
        "pretrained": True, "ema": 0.99, "gradient_clip": 1.0,
        "drop_last_train": True, "jitter": True, "amp": True,
        "threshold_grid": list(THRESHOLDS),
        "selection": "max_val_f1_over_common_threshold_grid",
        "pos_weight": prepared["audit"]["sampling"]["pos_weight"],
        "dice_smooth": SMOOTH, "bce_weight": BCE_WEIGHT,
        "dataset_sha256": prepared["audit"]["dataset_sha256"],
        "code_sha256": {k: source_sha256(p) for k, p in FILES.items()},
        "script_sha256": source_sha256(Path(__file__)),
        "torch_version": str(torch.__version__),
    }


def ensure_protocol(prepared, scene_batch):
    RUNS.mkdir(parents=True, exist_ok=True)
    settings = protocol(prepared, scene_batch)
    path = RUNS / "protocol.json"
    if path.exists():
        if not protocols_compatible(json.loads(path.read_text(encoding="utf-8")), settings):
            raise RuntimeError("Protocole V2 différent. Ne pas mélanger les expériences.")
    else:
        atomic_json(path, settings)
    return settings


def initial_rows():
    return [{"run_id": f"{name}_v2", "model": "siamese_unet_v2",
             "loss": name, "status": "pending"} for name in LOSS_NAMES]


def write_csv(rows):
    tmp = CSV_PATH.with_suffix(".csv.tmp")
    with tmp.open("w", encoding="utf-8", newline="") as f:
        output = csv.DictWriter(f, fieldnames=FIELDS)
        output.writeheader()
        output.writerows(rows)
    os.replace(tmp, CSV_PATH)


def read_csv():
    if not CSV_PATH.exists():
        write_csv(initial_rows())
    with CSV_PATH.open(newline="", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        rows = list(reader)
        if reader.fieldnames != FIELDS:
            raise ValueError("Schéma CSV différent de la version 2.")
    if len(rows) != 4 or {r["run_id"] for r in rows} != {
        f"{name}_v2" for name in LOSS_NAMES
    } or any(None in r for r in rows):
        raise ValueError("Lignes du CSV invalides.")
    return rows


def update_csv(name, values):
    rows = read_csv()
    row = next(r for r in rows if r["run_id"] == f"{name}_v2")
    row.update(values)
    write_csv(rows)


def run_experiment(name, prepared, scene_batch=SCENE_BATCH):
    """Entraîne puis sélectionne le checkpoint et le seuil sur validation seule."""
    device = require_gpu()
    if name not in LOSS_NAMES:
        raise ValueError(f"Perte inconnue : {name}")
    read_csv()
    settings = ensure_protocol(prepared, scene_batch)
    folder = RUNS / f"{name}_v2"
    folder.mkdir(exist_ok=True)
    last, best = folder / "last.pt", folder / "best.pt"
    result_path = folder / "validation.json"
    if result_path.is_file():
        if not best.is_file():
            raise FileNotFoundError(best)
        print(name, ": validation déjà terminée.")
        return json.loads(result_path.read_text(encoding="utf-8"))

    train = dataset(prepared, "train")
    val = loader(dataset(prepared, "val"))
    seed_everything(SEED)
    model = model_module.SiameseUNet(pretrained=not last.exists()).to(device)
    ema = new_ema(model)
    optimizer = new_optimizer(model)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=MAX_EPOCHS)
    scaler = torch.amp.GradScaler("cuda")
    criterion = criterion_for(name, prepared, device)
    stopper = EarlyStopping()

    first, best_epoch, best_score, best_threshold = 1, 0, -1.0, None
    elapsed, history, stop_reason = 0.0, [], None

    if last.exists():
        ck = torch.load(last, map_location="cpu", weights_only=True)
        if not protocols_compatible(ck["protocol"], settings) or ck["loss"] != name:
            raise RuntimeError("Checkpoint incompatible avec le protocole.")
        model.load_state_dict(ck["model"])
        ema.load_state_dict(ck["ema"])
        optimizer.load_state_dict(ck["optimizer"])
        scheduler.load_state_dict(ck["scheduler"])
        scaler.load_state_dict(ck["scaler"])
        stopper.load_state_dict(ck["early_stopping"])
        first = ck["epoch"] + 1
        best_epoch, best_score = ck["best_epoch"], ck["best_score"]
        best_threshold = ck["best_threshold"]
        history, elapsed, stop_reason = ck["history"], ck["elapsed"], ck["stop_reason"]
        if best_epoch == ck["epoch"]:
            atomic_save(best, ema.module.state_dict())  # récupère un best manquant
        elif not best.exists():
            raise FileNotFoundError(best)
        del ck
        print(f"Reprise {name} : époque {first}, patience {stopper.wait}/{PATIENCE}")
    elif best.exists():
        raise RuntimeError("best.pt présent sans last.pt ; vérifier avant de continuer.")

    update_csv(name, {"status": "running"})
    for epoch in range(first, MAX_EPOCHS + 1):
        if stop_reason is not None:
            break
        seed_everything(SEED + epoch)
        start = time.perf_counter()
        train_batches = loader(train, training=True, seed=SEED + epoch,
                               scene_batch=scene_batch)
        train_loss = train_epoch(model, ema, train_batches, criterion, optimizer, scaler, device)
        scores, val_loss = evaluate(ema.module, val, device, criterion=criterion)
        threshold = pick_threshold(scores)
        score = scores[threshold]["f1"]
        scheduler.step()
        elapsed += time.perf_counter() - start

        improved = score > best_score
        if improved:
            best_epoch, best_score, best_threshold = epoch, score, threshold
        should_stop = stopper.step(score)
        if should_stop:
            stop_reason = "early_stopping"
        elif epoch == MAX_EPOCHS:
            stop_reason = "max_epochs"

        history.append({"epoch": epoch, "train_loss": train_loss, "val_loss": val_loss,
                        "threshold": threshold, "patience_count": stopper.wait,
                        **{m: scores[threshold][m] for m in METRICS}})
        atomic_save(last, {
            "protocol": settings, "loss": name, "epoch": epoch,
            "model": model.state_dict(), "ema": ema.state_dict(),
            "optimizer": optimizer.state_dict(), "scheduler": scheduler.state_dict(),
            "scaler": scaler.state_dict(), "early_stopping": stopper.state_dict(),
            "best_epoch": best_epoch, "best_score": best_score,
            "best_threshold": best_threshold, "history": history,
            "elapsed": elapsed, "stop_reason": stop_reason
        })
        if improved:
            atomic_save(best, ema.module.state_dict())
        atomic_json(folder / "history.json", history)
        print(f"{name} | {epoch}/{MAX_EPOCHS} | train={train_loss:.4f} val={val_loss:.4f}"
              f" | F1={score:.4f} IoU={scores[threshold]['iou']:.4f}"
              f" | seuil={threshold:.1f} | patience={stopper.wait}/{PATIENCE}", flush=True)

    if not history or not best.is_file():
        raise RuntimeError("Aucun modèle validé.")
    model.load_state_dict(torch.load(best, map_location="cpu", weights_only=True))
    scores, validation_loss = evaluate(model, val, device, thresholds=(best_threshold,),
                                      criterion=criterion)
    metrics = scores[best_threshold]
    result = {"loss": name, "epochs_completed": history[-1]["epoch"],
              "best_epoch": best_epoch, "threshold": best_threshold,
              "stop_reason": stop_reason, "val_loss": validation_loss, "validation": metrics}
    values = {
        "status": "validation_done", "seed": SEED, "scene_batch": scene_batch,
        "patch_batch": settings["crop_batch"], "max_epochs": MAX_EPOCHS,
        "patience": PATIENCE, "min_delta": MIN_DELTA,
        "epochs_completed": result["epochs_completed"], "best_epoch": best_epoch,
        "stop_reason": stop_reason,
        "pos_weight": settings["pos_weight"] if name == "weighted_bce" else "",
        "bce_weight": BCE_WEIGHT if name == "bce_dice" else "",
        "dice_smooth": SMOOTH if name in ("dice", "bce_dice") else "",
        "threshold": best_threshold, "train_time_seconds": round(elapsed, 2),
        "checkpoint_path": str(best.relative_to(ROOT)),
        "dataset_sha256": settings["dataset_sha256"],
        "model_sha256": settings["code_sha256"]["model"],
        "train_sha256": settings["code_sha256"]["train"],
        "val_loss": validation_loss, **{f"val_{m}": metrics[m] for m in METRICS}
    }
    update_csv(name, values)
    atomic_json(folder / "history.json", history)
    atomic_json(result_path, result)
    print(json.dumps(result, indent=2))
    return result


def evaluate_tests(prepared):
    """Test indépendant après les quatre validations ; aucun réglage sur test."""
    device = require_gpu()
    settings = json.loads((RUNS / "protocol.json").read_text(encoding="utf-8"))
    if not protocols_compatible(settings, protocol(prepared, settings["scene_batch"])):
        raise RuntimeError("Protocole modifié depuis l'entraînement.")
    validations = {}
    for name in LOSS_NAMES:
        path = RUNS / f"{name}_v2" / "validation.json"
        if not path.is_file():
            raise RuntimeError(f"Validation manquante : {name}")
        validations[name] = json.loads(path.read_text(encoding="utf-8"))
    ranked = sorted(LOSS_NAMES, key=lambda n: validations[n]["validation"]["f1"],
                    reverse=True)
    print("Classement fixé sur validation :", ranked)
    test = loader(dataset(prepared, "test"))
    results = {}
    for name in ranked:
        folder = RUNS / f"{name}_v2"
        threshold = validations[name]["threshold"]
        model = model_module.SiameseUNet(pretrained=False).to(device)
        model.load_state_dict(torch.load(folder / "best.pt", map_location="cpu", weights_only=True))
        scores, _ = evaluate(model, test, device, thresholds=(threshold,))
        results[name] = scores[threshold]
        update_csv(name, {"status": "completed",
                          **{f"test_{m}": results[name][m] for m in METRICS}})
        atomic_json(folder / "test.json", {"threshold": threshold, "test": results[name]})
        print(name, results[name])
        del model
    return results
