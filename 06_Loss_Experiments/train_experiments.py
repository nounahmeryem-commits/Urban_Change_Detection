"""Comparaison contrôlée de quatre pertes sur le Siamese U-Net.

À placer dans 06_Loss_Experiments, à côté de losses.py.
Le modèle du membre 3 et le Dataset du projet restent inchangés.

Dans Colab :
    estimate = pilot()
    result = run_experiment("bce", epochs=...)
    # Après les quatre expériences :
    evaluate_tests()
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

import numpy as np
import torch
from torch.utils.data import DataLoader

ROOT = Path(__file__).resolve().parent.parent
FOLDER = ROOT / "06_Loss_Experiments"
RUNS = FOLDER / "runs"
CSV_PATH = FOLDER / "comparison_results.csv"

SEED = 42
BATCH_SIZE = 8
LEARNING_RATE = 1e-4
WEIGHT_DECAY = 1e-4
WORKERS = 2
SMOOTH = 1.0
BCE_WEIGHT = 0.5
THRESHOLDS = (0.3, 0.4, 0.5, 0.6, 0.7)
LOSS_NAMES = ("bce", "weighted_bce", "dice", "bce_dice")

# Chargement explicite des modules existants, sans exécuter leurs notebooks.
def load_module(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


FILES = {
    "config": ROOT / "02_Data_Preprocessing/config.py",
    "dataset": ROOT / "02_Data_Preprocessing/02_dataset.py",
    "model": ROOT / "05_Siamese_UNet/model.py",
    "losses": FOLDER / "losses.py",
}
sys.dont_write_bytecode = True
config = load_module("config", FILES["config"])
dataset_module = load_module("project_dataset", FILES["dataset"])
model_module = load_module("project_model", FILES["model"])
loss_module = load_module("project_losses", FILES["losses"])
POS_WEIGHT = float(config.POS_WEIGHT_CANDIDATE)


def require_gpu():
    if not torch.cuda.is_available():
        raise RuntimeError("Active le GPU dans Colab avant de continuer.")
    return torch.device("cuda")


def seed_everything(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True


def make_dataset(split):
    return dataset_module.LEVIRDataset(
        split=split,
        patch_root=Path(os.environ.get("URBAN_PATCH_ROOT", str(config.PATCH_ROOT))),
        normalize=True, augment=(split == "train")
    )


def make_loader(dataset, train=False, seed=SEED):
    # Un générateur par époque permet de retrouver l'ordre des données
    # après une coupure, et de le reproduire entre les quatre pertes.
    generator = torch.Generator().manual_seed(seed)
    return DataLoader(
        dataset, batch_size=BATCH_SIZE, shuffle=train,
        num_workers=WORKERS, pin_memory=True, generator=generator,
        drop_last=False,
    )


def criterion_for(name, device):
    return loss_module.build_loss(
        name, pos_weight=POS_WEIGHT, smooth=SMOOTH, bce_weight=BCE_WEIGHT
    ).to(device)


def train_epoch(model, loader, criterion, optimizer, scaler, device, limit=None):
    model.train()
    total_loss, n = 0.0, 0

    for i, (a, b, mask) in enumerate(loader):
        a, b, mask = (x.to(device, non_blocking=True) for x in (a, b, mask))
        optimizer.zero_grad(set_to_none=True)

        # Le modèle bénéficie de la précision mixte ; la perte utilise
        # des logits float32 pour éviter des sommes Dice en float16.
        with torch.autocast(device_type="cuda", dtype=torch.float16):
            logits = model(a, b)
        loss = criterion(logits.float(), mask)
        if not torch.isfinite(loss).item():
            raise RuntimeError("Perte non finie : entraînement interrompu.")

        scaler.scale(loss).backward()
        scaler.unscale_(optimizer)
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        scaler.step(optimizer)
        scaler.update()

        total_loss += loss.item() * a.shape[0]
        n += a.shape[0]
        if limit is not None and i + 1 >= limit:
            break

    return total_loss / n


def metrics_from_counts(tp, fp, fn, tn):
    """Métriques globales : chaque pixel du split compte une fois."""
    return {
        "accuracy": (tp + tn) / max(tp + fp + fn + tn, 1),
        "precision": tp / max(tp + fp, 1),
        "recall": tp / max(tp + fn, 1),
        "f1": 2 * tp / max(2 * tp + fp + fn, 1),
        "iou": tp / max(tp + fp + fn, 1),
    }


@torch.no_grad()
def evaluate(model, loader, device, thresholds=(0.5,), limit=None):
    model.eval()
    counts = {t: torch.zeros(4, dtype=torch.int64, device=device) for t in thresholds}

    for i, (a, b, mask) in enumerate(loader):
        a, b, mask = (x.to(device, non_blocking=True) for x in (a, b, mask))
        with torch.autocast(device_type="cuda", dtype=torch.float16):
            logits = model(a, b)
        probabilities = torch.sigmoid(logits.float())
        target = mask > 0.5
        for threshold in thresholds:
            prediction = probabilities > threshold
            counts[threshold] += torch.stack((
                (prediction & target).sum(),
                (prediction & ~target).sum(),
                (~prediction & target).sum(),
                (~prediction & ~target).sum(),
            ))
        if limit is not None and i + 1 >= limit:
            break

    return {
        t: metrics_from_counts(*v.cpu().tolist())
        for t, v in counts.items()
    }


def pilot(train_batches=20, val_batches=10):
    """Test GPU rapide, sans sauvegarde de poids ni de scores dans le CSV."""
    if train_batches < 1 or val_batches < 1:
        raise ValueError("Les nombres de batches doivent être positifs.")
    device = require_gpu()
    seed_everything(SEED)
    train_loader = make_loader(make_dataset("train"), train=True)
    val_loader = make_loader(make_dataset("val"))
    model = model_module.SiameseUNet(pretrained=False).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=LEARNING_RATE,
                                  weight_decay=WEIGHT_DECAY)
    scaler = torch.amp.GradScaler("cuda")
    criterion = criterion_for("bce", device)

    torch.cuda.reset_peak_memory_stats()
    torch.cuda.synchronize()
    start = time.perf_counter()
    train_epoch(model, train_loader, criterion, optimizer, scaler, device,
                limit=train_batches)
    torch.cuda.synchronize()
    train_seconds = time.perf_counter() - start

    start = time.perf_counter()
    evaluate(model, val_loader, device, limit=val_batches)
    torch.cuda.synchronize()
    val_seconds = time.perf_counter() - start

    estimate = (train_seconds * len(train_loader) / min(train_batches, len(train_loader))
                + val_seconds * len(val_loader) / min(val_batches, len(val_loader)))
    print("GPU :", torch.cuda.get_device_name(0))
    print("Patches train / val :", len(train_loader.dataset), "/", len(val_loader.dataset))
    print("Batches train / val :", len(train_loader), "/", len(val_loader))
    print(f"Durée estimée par époque : {estimate / 60:.2f} min")
    print(f"Mémoire GPU maximale allouée : {torch.cuda.max_memory_allocated() / 2**30:.2f} Gio")
    print("Pilot réussi. Aucun résultat expérimental enregistré.")
    return estimate


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def protocol(epochs):
    if not isinstance(epochs, int) or epochs <= 0:
        raise ValueError("epochs doit être un entier positif.")
    return {
        "epochs": epochs, "seed": SEED, "batch_size": BATCH_SIZE,
        "optimizer": "AdamW", "learning_rate": LEARNING_RATE,
        "weight_decay": WEIGHT_DECAY, "workers": WORKERS,
        "pretrained": True, "augment_train": True, "normalization": "train_rgb",
        "amp": True, "gradient_clip": 1.0, "scheduler": "CosineAnnealingLR",
        "pos_weight": POS_WEIGHT, "smooth": SMOOTH, "bce_weight": BCE_WEIGHT,
        "checkpoint_threshold": 0.5, "thresholds": list(THRESHOLDS),
        "sha256": {name: digest(path) for name, path in FILES.items()},
        "script_sha256": digest(Path(__file__)),
        "torch_version": str(torch.__version__),
    }


def atomic_json(path, data):
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(data, indent=2), encoding="utf-8")
    os.replace(tmp, path)


def atomic_torch_save(path, data):
    tmp = path.with_suffix(path.suffix + ".tmp")
    torch.save(data, tmp)
    os.replace(tmp, path)


def ensure_protocol(epochs):
    settings = protocol(epochs)
    RUNS.mkdir(parents=True, exist_ok=True)
    path = RUNS / "protocol.json"
    if path.exists():
        saved = json.loads(path.read_text(encoding="utf-8"))
        if saved != settings:
            raise ValueError("Protocole différent : conserver les mêmes paramètres et fichiers "
                             "pour les quatre expériences.")
    else:
        atomic_json(path, settings)
    return settings


def read_csv():
    with CSV_PATH.open(newline="", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        rows = list(reader)
        fields = reader.fieldnames
    if not fields or len(rows) != len(LOSS_NAMES):
        raise ValueError("Le CSV doit contenir une ligne par fonction de perte.")
    if {row["run_id"] for row in rows} != {f"{name}_01" for name in LOSS_NAMES}:
        raise ValueError("Identifiants inattendus dans comparison_results.csv.")
    return fields, rows


def update_csv(name, values):
    fields, rows = read_csv()
    if not set(values).issubset(fields):
        raise ValueError("Colonnes manquantes dans le CSV.")
    row = next(r for r in rows if r["run_id"] == f"{name}_01")
    if row["loss"] != name:
        raise ValueError("La fonction de perte ne correspond pas au run_id.")
    row.update(values)
    tmp = CSV_PATH.with_suffix(".csv.tmp")
    with tmp.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)
    os.replace(tmp, CSV_PATH)


def run_experiment(name, epochs):
    """Entraîne une perte et choisit son seuil uniquement sur la validation."""
    if name not in LOSS_NAMES:
        raise ValueError("Fonction de perte inconnue.")
    device = require_gpu()
    read_csv()
    settings = ensure_protocol(epochs)
    directory = RUNS / f"{name}_01"
    directory.mkdir(exist_ok=True)
    last_path, best_path = directory / "last.pt", directory / "best.pt"
    result_path = directory / "validation.json"

    # Si l'expérience est terminée, ne pas la réentraîner.
    if result_path.exists():
        result = json.loads(result_path.read_text(encoding="utf-8"))
        if not best_path.is_file():
            raise FileNotFoundError(best_path)
        print("Expérience déjà terminée :", name)
        return result

    train_data, val_data = make_dataset("train"), make_dataset("val")
    val_loader = make_loader(val_data)
    seed_everything(SEED)
    model = model_module.SiameseUNet(pretrained=not last_path.exists()).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=LEARNING_RATE,
                                  weight_decay=WEIGHT_DECAY)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs)
    scaler = torch.amp.GradScaler("cuda")
    criterion = criterion_for(name, device)

    start_epoch, best_f1, best_epoch, elapsed = 1, -1.0, 0, 0.0
    history = []
    if last_path.exists():
        # Ce checkpoint est créé par notre propre script exclusivement.
        checkpoint = torch.load(last_path, map_location="cpu", weights_only=True)
        if checkpoint["protocol"] != settings or checkpoint["loss"] != name:
            raise ValueError("Checkpoint incompatible.")
        model.load_state_dict(checkpoint["model"])
        optimizer.load_state_dict(checkpoint["optimizer"])
        scheduler.load_state_dict(checkpoint["scheduler"])
        scaler.load_state_dict(checkpoint["scaler"])
        start_epoch = checkpoint["epoch"] + 1
        best_f1, best_epoch = checkpoint["best_f1"], checkpoint["best_epoch"]
        history, elapsed = checkpoint["history"], checkpoint["elapsed"]
        # Si Colab s'est interrompu entre last.pt et best.pt, la dernière
        # époque est une meilleure époque si et seulement si ces indices coïncident.
        if best_epoch == checkpoint["epoch"]:
            atomic_torch_save(best_path, checkpoint["model"])
        elif not best_path.exists():
            raise FileNotFoundError(best_path)
        print(f"Reprise {name} à l'époque {start_epoch}/{epochs}")
    elif best_path.exists():
        raise RuntimeError("Checkpoint best.pt sans last.pt : vérifier le dossier avant reprise.")

    update_csv(name, {"status": "running"})
    for epoch in range(start_epoch, epochs + 1):
        seed_everything(SEED + epoch)
        start = time.perf_counter()
        train_loader = make_loader(train_data, train=True, seed=SEED + epoch)
        train_loss = train_epoch(model, train_loader, criterion, optimizer, scaler, device)
        val = evaluate(model, val_loader, device)[0.5]
        scheduler.step()
        elapsed += time.perf_counter() - start

        history.append({"epoch": epoch, "train_loss": train_loss, **val})
        improved = val["f1"] > best_f1
        if improved:
            best_f1, best_epoch = val["f1"], epoch

        # Le dernier état complet est sauvegardé avant le meilleur.
        # En cas de coupure entre les deux fichiers, la reprise le reconstruit.
        atomic_torch_save(last_path, {
            "protocol": settings, "loss": name, "epoch": epoch,
            "model": model.state_dict(), "optimizer": optimizer.state_dict(),
            "scheduler": scheduler.state_dict(), "scaler": scaler.state_dict(),
            "best_f1": best_f1, "best_epoch": best_epoch,
            "history": history, "elapsed": elapsed,
        })
        if improved:
            atomic_torch_save(best_path, model.state_dict())
        atomic_json(directory / "history.json", history)
        print(f"{name} | époque {epoch}/{epochs} | loss={train_loss:.4f} "
              f"| val F1={val['f1']:.4f} | IoU={val['iou']:.4f}", flush=True)

    model.load_state_dict(torch.load(best_path, map_location="cpu", weights_only=True))
    candidates = evaluate(model, val_loader, device, thresholds=THRESHOLDS)
    # En cas d'égalité, préférer le seuil le plus proche de 0,5.
    threshold = max(THRESHOLDS, key=lambda t: (candidates[t]["f1"], -abs(t - 0.5)))
    val = candidates[threshold]
    result = {"loss": name, "best_epoch": best_epoch, "threshold": threshold,
              "validation": val}
    values = {
        "status": "validation_done",
        "model_revision": settings["sha256"]["model"],
        "seed": SEED, "batch_size": BATCH_SIZE, "optimizer": "AdamW",
        "learning_rate": LEARNING_RATE, "max_epochs": epochs,
        "epochs_completed": epochs, "best_epoch": best_epoch,
        "selection_metric": "val_f1", "threshold": threshold,
        "metric_aggregation": "global_pixels",
        "train_time_seconds": round(elapsed, 2),
        "checkpoint_path": str(best_path.relative_to(ROOT)),
        **{f"val_{metric}": value for metric, value in val.items()},
    }
    update_csv(name, values)
    atomic_json(result_path, result)
    print(json.dumps(result, indent=2))
    return result


def evaluate_tests():
    """Évalue le test après la fin des quatre validations.

    Le classement est établi sur la validation, jamais sur le test.
    """
    device = require_gpu()
    settings = json.loads((RUNS / "protocol.json").read_text(encoding="utf-8"))
    if settings != protocol(settings["epochs"]):
        raise ValueError("Le protocole a changé depuis les entraînements.")
    validations = {}
    for name in LOSS_NAMES:
        path = RUNS / f"{name}_01" / "validation.json"
        if not path.is_file():
            raise RuntimeError(f"Termine d'abord la validation de {name}.")
        validations[name] = json.loads(path.read_text(encoding="utf-8"))

    ranked = sorted(LOSS_NAMES, key=lambda n: validations[n]["validation"]["f1"],
                    reverse=True)
    print("Classement sur validation :", ranked)
    loader = make_loader(make_dataset("test"))
    results = {}
    for name in ranked:
        directory = RUNS / f"{name}_01"
        model = model_module.SiameseUNet(pretrained=False).to(device)
        model.load_state_dict(torch.load(directory / "best.pt", map_location="cpu",
                                         weights_only=True))
        threshold = validations[name]["threshold"]
        metrics = evaluate(model, loader, device, thresholds=(threshold,))[threshold]
        results[name] = metrics
        update_csv(name, {
            "status": "completed",
            **{f"test_{metric}": value for metric, value in metrics.items()},
        })
        atomic_json(directory / "test.json", metrics)
        print(name, metrics)
        del model
    return results
