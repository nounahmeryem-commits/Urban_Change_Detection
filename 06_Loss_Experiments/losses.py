"""Fonctions de perte pour la segmentation binaire des changements urbains.

Convention commune :
    logits et targets : tenseurs flottants de forme (B, 1, H, W).
    targets : masques binaires 0/1 issus du Dataset LEVIR-CD.
    logits : sortie brute du modèle, sans sigmoid préalable.

Chaque fonction retourne une perte scalaire à minimiser.
"""

import math

import torch
from torch import nn


def _check_inputs(logits, targets):
    """Vérifie le contrat de forme, de type et de périphérique."""
    if logits.ndim != 4 or logits.shape[1] != 1 or logits.numel() == 0:
        raise ValueError("Les logits doivent avoir la forme (B, 1, H, W), non vide.")
    if logits.shape != targets.shape:
        raise ValueError("Les logits et les masques doivent avoir la même forme.")
    if not logits.is_floating_point() or not targets.is_floating_point():
        raise TypeError("Les logits et les masques doivent être flottants.")
    if logits.device != targets.device:
        raise ValueError("Les logits et les masques doivent être sur le même device.")

    # Les valeurs binaires des masques sont contrôlées dans le Dataset.
    # Éviter de refaire un contrôle de tous les pixels à chaque batch sur GPU.


class BCELoss(nn.Module):
    """BCE moyenne sur les pixels, calculée directement à partir des logits."""

    def __init__(self):
        super().__init__()
        self.criterion = nn.BCEWithLogitsLoss(reduction="mean")

    def forward(self, logits, targets):
        _check_inputs(logits, targets)
        return self.criterion(logits, targets)


class WeightedBCELoss(nn.Module):
    """BCE qui pondère la contribution de la classe positive (changement)."""

    def __init__(self, pos_weight):
        super().__init__()
        pos_weight = float(pos_weight)
        if not math.isfinite(pos_weight) or pos_weight <= 0:
            raise ValueError("pos_weight doit être fini et strictement positif.")

        # Le poids est conservé dans le module PyTorch ; appeler loss.to(device)
        # lors de l'intégration avec un modèle CPU ou GPU.
        self.criterion = nn.BCEWithLogitsLoss(
            pos_weight=torch.tensor(pos_weight, dtype=torch.float32),
            reduction="mean",
        )

    def forward(self, logits, targets):
        _check_inputs(logits, targets)
        return self.criterion(logits, targets)


class DiceLoss(nn.Module):
    """Soft Dice global sur le batch, sans seuillage des probabilités.

    D = (2 * intersection + smooth) / (somme(p) + somme(y) + smooth)
    loss = 1 - D

    Le lissage positif évite une division par zéro, y compris pour un lot
    ne contenant aucun pixel de changement.
    """

    def __init__(self, smooth=1.0):
        super().__init__()
        self.smooth = float(smooth)
        if not math.isfinite(self.smooth) or self.smooth <= 0:
            raise ValueError("smooth doit être fini et strictement positif.")

    def forward(self, logits, targets):
        _check_inputs(logits, targets)

        # Sommes en float32 au minimum, y compris en précision mixte.
        if logits.dtype in (torch.float16, torch.bfloat16):
            logits = logits.float()
        probabilities = torch.sigmoid(logits)
        targets = targets.to(dtype=probabilities.dtype)

        intersection = (probabilities * targets).sum()
        denominator = probabilities.sum() + targets.sum()
        dice = (2.0 * intersection + self.smooth) / (
            denominator + self.smooth
        )
        return 1.0 - dice


class BCEDiceLoss(nn.Module):
    """Combinaison de BCE non pondérée et de Soft Dice."""

    def __init__(self, bce_weight=0.5, smooth=1.0):
        super().__init__()
        self.bce_weight = float(bce_weight)
        if not math.isfinite(self.bce_weight) or not 0 <= self.bce_weight <= 1:
            raise ValueError("bce_weight doit être compris entre 0 et 1.")

        self.bce = BCELoss()
        self.dice = DiceLoss(smooth=smooth)

    def forward(self, logits, targets):
        return (
            self.bce_weight * self.bce(logits, targets)
            + (1.0 - self.bce_weight) * self.dice(logits, targets)
        )


def build_loss(name, *, pos_weight=None, smooth=1.0, bce_weight=0.5):
    """Construit une perte à partir du nom retenu pour les expériences.

    Pour weighted_bce, fournir le poids calculé uniquement sur train.
    """

    if name == "bce":
        return BCELoss()
    if name == "weighted_bce":
        if pos_weight is None:
            raise ValueError("Fournir pos_weight calculé sur train.")
        return WeightedBCELoss(pos_weight)
    if name == "dice":
        return DiceLoss(smooth=smooth)
    if name == "bce_dice":
        return BCEDiceLoss(bce_weight=bce_weight, smooth=smooth)

    raise ValueError(f"Fonction de perte inconnue : {name}")
