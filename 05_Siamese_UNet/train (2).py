"""Entraînement et validation du Siamese U-Net sur LEVIR-CD.

Usage : python train.py --data "/chemin/LEVIR CD" --out /chemin/modele
"""
import argparse
import json
import os
import random
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image
from torch.optim.swa_utils import AveragedModel, get_ema_multi_avg_fn
from torch.utils.data import DataLoader, Dataset
from torchvision.transforms import ColorJitter

from model import SiameseUNet

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
MEAN = np.array([0.485, 0.456, 0.406], dtype=np.float32)
STD = np.array([0.229, 0.224, 0.225], dtype=np.float32)
CROP, CROPS_PAR_IMAGE = 256, 4


def vers_tenseur(img):
    x = (np.asarray(img, dtype=np.float32) / 255.0 - MEAN) / STD
    return torch.from_numpy(x.transpose(2, 0, 1).copy())


class LEVIRDataset(Dataset):
    """Entraînement : tuiles aléatoires augmentées. Validation et test : image entière."""

    def __init__(self, root, split, train=False, jitter=False):
        self.dossier = Path(root) / split
        self.noms = sorted(p.name for p in (self.dossier / "A").glob("*.png"))
        assert self.noms, f"Aucune image dans {self.dossier / 'A'}"
        self.train = train
        self.jitter = ColorJitter(0.3, 0.3, 0.3, 0.05) if jitter else None

    def __len__(self):
        return len(self.noms)

    def __getitem__(self, i):
        nom = self.noms[i]
        A = Image.open(self.dossier / "A" / nom).convert("RGB")
        B = Image.open(self.dossier / "B" / nom).convert("RGB")
        if self.jitter:                      # tirage séparé pour avant et après
            A, B = self.jitter(A), self.jitter(B)
        A, B = np.asarray(A), np.asarray(B)
        L = np.asarray(Image.open(self.dossier / "label" / nom).convert("L"))
        L = (L > 127).astype(np.float32)
        if not self.train:
            return vers_tenseur(A), vers_tenseur(B), torch.from_numpy(L)[None]
        h, w = L.shape
        As, Bs, Ls = [], [], []
        for _ in range(CROPS_PAR_IMAGE):
            y, x = random.randint(0, h - CROP), random.randint(0, w - CROP)
            if random.random() < 0.5 and L.any():   # une fois sur deux : viser un changement
                ys, xs = np.nonzero(L)
                i_px = random.randrange(len(ys))
                y = min(max(ys[i_px] - random.randrange(CROP), 0), h - CROP)
                x = min(max(xs[i_px] - random.randrange(CROP), 0), w - CROP)
            a, b, l = (z[y:y + CROP, x:x + CROP] for z in (A, B, L))
            if random.random() < 0.5:
                a, b, l = a[:, ::-1], b[:, ::-1], l[:, ::-1]
            if random.random() < 0.5:
                a, b, l = a[::-1], b[::-1], l[::-1]
            k = random.randint(0, 3)
            if k:
                a, b, l = np.rot90(a, k), np.rot90(b, k), np.rot90(l, k)
            As.append(vers_tenseur(a))
            Bs.append(vers_tenseur(b))
            Ls.append(torch.from_numpy(l.copy())[None])
        return torch.stack(As), torch.stack(Bs), torch.stack(Ls)


def perte(logits, cible):
    """BCE (avec logits) + Dice."""
    bce = F.binary_cross_entropy_with_logits(logits, cible)
    p = torch.sigmoid(logits)
    dice = 1 - (2 * (p * cible).sum() + 1) / (p.sum() + cible.sum() + 1)
    return bce + dice


@torch.no_grad()
def evaluer(model, loader, seuil=0.5):
    model.eval()
    tp = fp = fn = 0
    for a, b, l in loader:
        a, b, l = a.to(DEVICE), b.to(DEVICE), l.to(DEVICE)
        with torch.autocast(DEVICE, enabled=DEVICE == "cuda"):
            p = torch.sigmoid(model(a, b)) > seuil
        t = l > 0.5
        tp += (p & t).sum().item()
        fp += (p & ~t).sum().item()
        fn += (~p & t).sum().item()
    prec, rec = tp / max(tp + fp, 1), tp / max(tp + fn, 1)
    return {"precision": prec, "rappel": rec,
            "F1": 2 * prec * rec / max(prec + rec, 1e-9), "IoU": tp / max(tp + fp + fn, 1)}


def entrainer(data, out, epochs=60, lr=1e-4, batch=2, workers=2, jitter=False, seed=42, loss_fn=perte):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    os.makedirs(out, exist_ok=True)
    last, best = os.path.join(out, "last.pt"), os.path.join(out, "meilleur.pt")

    train_loader = DataLoader(LEVIRDataset(data, "train", train=True, jitter=jitter), batch_size=batch,
                              shuffle=True, num_workers=workers, drop_last=True, pin_memory=True)
    val_loader = DataLoader(LEVIRDataset(data, "val"), batch_size=2, num_workers=workers)
    test_loader = DataLoader(LEVIRDataset(data, "test"), batch_size=2, num_workers=workers)

    model = SiameseUNet(pretrained=True).to(DEVICE)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs)
    scaler = torch.amp.GradScaler("cuda", enabled=DEVICE == "cuda")
    ema = AveragedModel(model, multi_avg_fn=get_ema_multi_avg_fn(0.99), use_buffers=True)
    debut, meilleur_f1, historique = 0, -1.0, []

    if os.path.exists(last):                 # reprise après une coupure
        ck = torch.load(last, map_location=DEVICE, weights_only=False)
        epochs = ck["sched"]["T_max"]
        model.load_state_dict(ck["model"])
        opt.load_state_dict(ck["opt"])
        sched.load_state_dict(ck["sched"])
        ema.load_state_dict(ck["ema"])
        debut, meilleur_f1, historique = ck["epoch"] + 1, ck["meilleur_f1"], ck["historique"]
    elif os.path.exists(best):
        debut = epochs                       # déjà entraîné : évaluation seulement

    for ep in range(debut, epochs):
        model.train()
        total = 0.0
        for a, b, l in train_loader:
            a, b, l = (z.flatten(0, 1).to(DEVICE, non_blocking=True) for z in (a, b, l))
            opt.zero_grad(set_to_none=True)
            with torch.autocast(DEVICE, enabled=DEVICE == "cuda"):
                loss = loss_fn(model(a, b), l)
            scaler.scale(loss).backward()
            scaler.unscale_(opt)
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            scaler.step(opt)
            scaler.update()
            ema.update_parameters(model)
            total += loss.item()
        sched.step()
        m = evaluer(ema.module, val_loader)
        historique.append({"epoch": ep + 1, "perte": total / len(train_loader), **m})
        if m["F1"] > meilleur_f1:
            meilleur_f1 = m["F1"]
            torch.save(ema.module.state_dict(), best)
        torch.save({"model": model.state_dict(), "ema": ema.state_dict(), "opt": opt.state_dict(),
                    "sched": sched.state_dict(), "epoch": ep, "meilleur_f1": meilleur_f1,
                    "historique": historique}, last + ".tmp")
        os.replace(last + ".tmp", last)
        print(f"Époque {ep + 1:2d}/{epochs} | perte {total / len(train_loader):.4f} "
              f"| val F1 {m['F1']:.4f} IoU {m['IoU']:.4f}")

    # Seuil choisi sur la validation, puis évaluation du test
    model.load_state_dict(torch.load(best, map_location=DEVICE))
    f1 = {s: evaluer(model, val_loader, s)["F1"] for s in (0.3, 0.4, 0.5, 0.6, 0.7)}
    seuil = max(f1, key=f1.get)
    res = {"seuil": seuil, "val": evaluer(model, val_loader, seuil),
           "test": evaluer(model, test_loader, seuil)}
    with open(os.path.join(out, "resultats.json"), "w") as f:
        json.dump(res, f, indent=2)
    print(json.dumps(res, indent=2))
    return model, historique, res


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True, help="dossier contenant train, val et test")
    ap.add_argument("--out", required=True, help="dossier des poids et des résultats")
    ap.add_argument("--epochs", type=int, default=60)
    ap.add_argument("--color-jitter", action="store_true")
    args = ap.parse_args()
    entrainer(args.data, args.out, epochs=args.epochs, jitter=args.color_jitter)
