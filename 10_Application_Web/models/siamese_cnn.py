
"""
Projet : Urban Change Detection using Deep Learning
Modèle : Siamese CNN
Dataset : LEVIR-CD

Architecture du réseau Siamese CNN pour la détection
des changements urbains à partir d'images multitemporelles.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F


# ==================================================
# 1. BLOC CONVOLUTIF
# ==================================================

class ConvBlock(nn.Module):

    def __init__(self, in_channels, out_channels):
        super().__init__()

        self.block = nn.Sequential(

            # Extraction des caractéristiques
            nn.Conv2d(
                in_channels=in_channels,
                out_channels=out_channels,
                kernel_size=3,
                padding=1
            ),

            # Normalisation des activations
            nn.BatchNorm2d(out_channels),

            # Fonction d'activation
            nn.ReLU(inplace=True),

            # Réduction des dimensions spatiales
            nn.MaxPool2d(
                kernel_size=2,
                stride=2
            )
        )

    def forward(self, x):
        return self.block(x)


# ==================================================
# 2. ENCODEUR CNN PARTAGÉ
# ==================================================

class SharedEncoder(nn.Module):

    def __init__(self):
        super().__init__()

        # Premier bloc convolutif
        self.block1 = ConvBlock(3, 32)

        # Deuxième bloc convolutif
        self.block2 = ConvBlock(32, 64)

        # Troisième bloc convolutif
        self.block3 = ConvBlock(64, 128)

    def forward(self, x):

        # Extraction progressive des caractéristiques
        x = self.block1(x)
        x = self.block2(x)
        x = self.block3(x)

        return x


# ==================================================
# 3. FUSION DES CARACTÉRISTIQUES
# ==================================================

def absolute_difference(f1, f2):

    # Calcul de la différence absolue
    return torch.abs(f1 - f2)


# ==================================================
# 4. TÊTE DE SEGMENTATION
# ==================================================

class SegmentationHead(nn.Module):

    def __init__(self):
        super().__init__()

        # Réduction du nombre de canaux
        self.conv = nn.Conv2d(
            in_channels=128,
            out_channels=1,
            kernel_size=1
        )

    def forward(self, x, output_size):

        # Transformation en un seul canal
        x = self.conv(x)

        # Restauration des dimensions spatiales
        x = F.interpolate(
            x,
            size=output_size,
            mode="bilinear",
            align_corners=False
        )

        return x


# ==================================================
# 5. MODÈLE SIAMESE CNN COMPLET
# ==================================================

class SiameseCNN(nn.Module):

    def __init__(self):
        super().__init__()

        # Encodeur CNN partagé
        self.encoder = SharedEncoder()

        # Tête de segmentation
        self.segmentation_head = SegmentationHead()

    def forward(self, t1, t2):

        # Vérification des dimensions des entrées
        if t1.shape != t2.shape:

            raise ValueError(
                "Les deux images doivent avoir "
                "les mêmes dimensions."
            )

        # Récupération des dimensions spatiales
        output_size = t1.shape[-2:]

        # Extraction des caractéristiques
        f1 = self.encoder(t1)
        f2 = self.encoder(t2)

        # Fusion par différence absolue
        difference = absolute_difference(f1, f2)

        # Production de la carte de logits
        logits = self.segmentation_head(
            difference,
            output_size
        )

        return logits
