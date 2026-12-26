
# ============================================================
# Projet : Urban Change Detection
# Modèle : Siamese CNN
# Dataset : LEVIR-CD
# Fichier : dataset.py
# ============================================================

import json
import random
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from PIL import Image
from torch.utils.data import Dataset, DataLoader


# ============================================================
# 1. CONFIGURATION
# ============================================================

IMAGE_SIZE = 1024
PATCH_SIZE = 256
MASK_THRESHOLD = 128

EXPECTED_PATCHES = {
    "train": 7120,
    "val": 1024,
    "test": 2048
}


# ============================================================
# 2. CHARGEMENT DES CONFIGURATIONS
# ============================================================

def load_json(file_path):

    file_path = Path(file_path)

    if not file_path.is_file():

        raise FileNotFoundError(
            f"Fichier introuvable : {file_path}"
        )

    with open(
        file_path,
        "r",
        encoding="utf-8"
    ) as file:

        return json.load(file)


def load_preprocessing_config(results_path):

    results_path = Path(results_path)

    normalization = load_json(
        results_path / "normalization_config.json"
    )

    augmentation = load_json(
        results_path / "augmentation_config.json"
    )

    dataloader = load_json(
        results_path / "dataloader_config.json"
    )

    return normalization, augmentation, dataloader


# ============================================================
# 3. CHARGEMENT DE L'INDEX DES PATCHES
# ============================================================

def load_patch_index(results_path):

    index_path = (
        Path(results_path) / "patch_index.csv"
    )

    if not index_path.is_file():

        raise FileNotFoundError(
            f"Index introuvable : {index_path}"
        )

    patch_index = pd.read_csv(index_path)

    required_columns = {
        "split",
        "image_name",
        "patch_id",
        "x",
        "y",
        "patch_size"
    }

    if not required_columns.issubset(
        patch_index.columns
    ):

        raise ValueError(
            "Colonnes manquantes dans l'index."
        )

    if not patch_index["split"].isin(
        EXPECTED_PATCHES
    ).all():

        raise ValueError("Ensemble inconnu dans l'index.")

    if not (patch_index["patch_size"] == PATCH_SIZE).all():

        raise ValueError("Taille de patch incorrecte.")

    for axis in ["x", "y"]:

        if not patch_index[axis].isin(
            range(0, IMAGE_SIZE, PATCH_SIZE)
        ).all():

            raise ValueError(
                f"Coordonnées invalides : {axis}"
            )

    if patch_index.duplicated(
        subset=["split", "image_name", "x", "y"]
    ).any():

        raise ValueError(
            "Des patches dupliqués ont été détectés."
        )

    for split, expected_count in EXPECTED_PATCHES.items():

        actual_count = (
            patch_index["split"] == split
        ).sum()

        if actual_count != expected_count:

            raise ValueError(
                f"{split} : {actual_count} patches "
                f"au lieu de {expected_count}."
            )

    return patch_index


# ============================================================
# 4. BINARISATION DES MASQUES
# ============================================================

def binarize_mask(mask_array):

    if mask_array.ndim != 2:

        raise ValueError(
            "Le masque doit être bidimensionnel."
        )

    values = set(
        np.unique(mask_array).tolist()
    )

    # Masque déjà binaire
    if values.issubset({0, 1}):

        return mask_array.astype(np.float32)

    # Masque en niveaux de gris
    if mask_array.dtype == np.uint8:

        return (
            mask_array >= MASK_THRESHOLD
        ).astype(np.float32)

    raise ValueError(
        "Format de masque non pris en charge."
    )


# ============================================================
# 5. NORMALISATION DES IMAGES
# ============================================================

def normalize_image(image, mean, std):

    if image.ndim != 3 or image.shape[2] != 3:

        raise ValueError(
            "L'image doit posséder trois canaux RGB."
        )

    if image.dtype != np.uint8:

        raise ValueError(
            "L'image doit être de type uint8."
        )

    mean = np.asarray(
        mean,
        dtype=np.float32
    )

    std = np.asarray(
        std,
        dtype=np.float32
    )

    if mean.shape != (3,) or std.shape != (3,):

        raise ValueError(
            "Paramètres RGB incorrects."
        )

    if not np.isfinite(mean).all():

        raise ValueError("Moyenne RGB invalide.")

    if not np.isfinite(std).all() or np.any(std <= 0):

        raise ValueError("Écart-type invalide.")

    # Mise à l'échelle
    image = image.astype(np.float32) / 255.0

    # Standardisation
    image = (image - mean) / std

    # Conversion HWC vers CHW
    image = np.transpose(
        image,
        (2, 0, 1)
    )

    return torch.from_numpy(
        np.ascontiguousarray(image)
    )


# ============================================================
# 6. DÉNORMALISATION POUR LA VISUALISATION
# ============================================================

def denormalize_image(image_tensor, mean, std):

    image = (
        image_tensor.detach()
        .cpu()
        .permute(1, 2, 0)
        .numpy()
    )

    mean = np.asarray(
        mean,
        dtype=np.float32
    )

    std = np.asarray(
        std,
        dtype=np.float32
    )

    image = image * std + mean

    return np.clip(image, 0, 1)


# ============================================================
# 7. DATA AUGMENTATION SYNCHRONISÉE
# ============================================================

def augment_triplet(t1, t2, mask, config, rng=None):

    if rng is None:

        rng = random

    if t1.shape != t2.shape:

        raise ValueError(
            "Dimensions différentes entre T1 et T2."
        )

    if t1.shape[:2] != mask.shape:

        raise ValueError(
            "Dimensions incompatibles avec le masque."
        )

    t1 = t1.copy()
    t2 = t2.copy()
    mask = mask.copy()

    transformations = []

    # Retournement horizontal
    if config["horizontal_flip"]:

        if rng.random() < config[
            "horizontal_flip_probability"
        ]:

            t1 = np.flip(t1, axis=1)
            t2 = np.flip(t2, axis=1)
            mask = np.flip(mask, axis=1)

            transformations.append(
                "Retournement horizontal"
            )

    # Retournement vertical
    if config["vertical_flip"]:

        if rng.random() < config[
            "vertical_flip_probability"
        ]:

            t1 = np.flip(t1, axis=0)
            t2 = np.flip(t2, axis=0)
            mask = np.flip(mask, axis=0)

            transformations.append(
                "Retournement vertical"
            )

    # Rotation
    if config["rotation"]:

        if rng.random() < config[
            "rotation_probability"
        ]:

            angle = rng.choice(
                config["rotation_angles"]
            )

            k = angle // 90

            t1 = np.rot90(
                t1, k=k, axes=(0, 1)
            )

            t2 = np.rot90(
                t2, k=k, axes=(0, 1)
            )

            mask = np.rot90(
                mask, k=k, axes=(0, 1)
            )

            transformations.append(
                f"Rotation de {angle} degrés"
            )

    return (
        np.ascontiguousarray(t1),
        np.ascontiguousarray(t2),
        np.ascontiguousarray(mask),
        transformations
    )


# ============================================================
# 8. CLASSE DATASET PYTORCH
# ============================================================

class LEVIRDataset(Dataset):

    def __init__(
        self,
        dataset_path,
        patch_index,
        split,
        mean,
        std,
        augment=False,
        augmentation_config=None
    ):

        self.dataset_path = Path(dataset_path)

        self.split = split

        self.mean = np.asarray(
            mean,
            dtype=np.float32
        )

        self.std = np.asarray(
            std,
            dtype=np.float32
        )

        self.augmentation_config = augmentation_config

        if split not in ["train", "val", "test"]:

            raise ValueError("Ensemble invalide.")

        self.augment = augment and split == "train"

        if self.augment and augmentation_config is None:

            raise ValueError(
                "Configuration d'augmentation manquante."
            )

        # Vérification des dossiers
        for folder in ["A", "B", "label"]:

            folder_path = (
                self.dataset_path / split / folder
            )

            if not folder_path.is_dir():

                raise FileNotFoundError(
                    f"Dossier introuvable : {folder_path}"
                )

        # Sélection des patches
        self.patch_index = (
            patch_index[
                patch_index["split"] == split
            ]
            .reset_index(drop=True)
            .copy()
        )

        if self.patch_index.empty:

            raise ValueError(
                f"Aucun patch disponible pour {split}."
            )

    def __len__(self):

        return len(self.patch_index)

    def __getitem__(self, idx):

        row = self.patch_index.iloc[idx]

        image_name = row["image_name"]

        x = int(row["x"])

        y = int(row["y"])

        patch_size = int(row["patch_size"])

        # Chemins des fichiers
        t1_path = (
            self.dataset_path
            / self.split
            / "A"
            / image_name
        )

        t2_path = (
            self.dataset_path
            / self.split
            / "B"
            / image_name
        )

        mask_path = (
            self.dataset_path
            / self.split
            / "label"
            / image_name
        )

        # Coordonnées du patch
        crop_box = (
            x,
            y,
            x + patch_size,
            y + patch_size
        )

        # Chargement de T1
        with Image.open(t1_path) as img:

            if img.size != (IMAGE_SIZE, IMAGE_SIZE):

                raise ValueError(
                    f"Dimensions invalides : {t1_path}"
                )

            t1 = np.array(
                img.convert("RGB").crop(crop_box)
            )

        # Chargement de T2
        with Image.open(t2_path) as img:

            if img.size != (IMAGE_SIZE, IMAGE_SIZE):

                raise ValueError(
                    f"Dimensions invalides : {t2_path}"
                )

            t2 = np.array(
                img.convert("RGB").crop(crop_box)
            )

        # Chargement du masque original
        with Image.open(mask_path) as img:

            if img.size != (IMAGE_SIZE, IMAGE_SIZE):

                raise ValueError(
                    f"Dimensions invalides : {mask_path}"
                )

            if img.mode not in ["1", "L"]:

                raise ValueError(
                    f"Mode de masque invalide : {img.mode}"
                )

            mask = np.array(img)

        # Binarisation avant découpage
        mask = binarize_mask(mask)

        # Extraction du patch
        mask = mask[
            y:y + patch_size,
            x:x + patch_size
        ]

        # Augmentation uniquement sur Train
        if self.augment:

            t1, t2, mask, _ = augment_triplet(
                t1,
                t2,
                mask,
                config=self.augmentation_config
            )

        # Normalisation RGB
        t1 = normalize_image(
            t1,
            self.mean,
            self.std
        )

        t2 = normalize_image(
            t2,
            self.mean,
            self.std
        )

        # Conversion du masque
        mask = torch.from_numpy(
            np.ascontiguousarray(
                mask,
                dtype=np.float32
            )
        ).unsqueeze(0)

        return t1, t2, mask


# ============================================================
# 9. CRÉATION DES TROIS DATASETS
# ============================================================

def create_datasets(dataset_path, results_path):

    patch_index = load_patch_index(
        results_path
    )

    normalization, augmentation, _ = (
        load_preprocessing_config(results_path)
    )

    if normalization["computed_on"] != "train":

        raise ValueError(
            "La normalisation doit être calculée sur Train."
        )

    mean = normalization["mean"]

    std = normalization["std"]

    augmentation_config = (
        augmentation["transformations"]
    )

    train_dataset = LEVIRDataset(
        dataset_path=dataset_path,
        patch_index=patch_index,
        split="train",
        mean=mean,
        std=std,
        augment=True,
        augmentation_config=augmentation_config
    )

    val_dataset = LEVIRDataset(
        dataset_path=dataset_path,
        patch_index=patch_index,
        split="val",
        mean=mean,
        std=std,
        augment=False
    )

    test_dataset = LEVIRDataset(
        dataset_path=dataset_path,
        patch_index=patch_index,
        split="test",
        mean=mean,
        std=std,
        augment=False
    )

    return train_dataset, val_dataset, test_dataset


# ============================================================
# 10. REPRODUCTIBILITÉ
# ============================================================

def seed_worker(worker_id):

    worker_seed = (
        torch.initial_seed() % (2 ** 32)
    )

    np.random.seed(worker_seed)

    random.seed(worker_seed)


def create_generator(seed):

    generator = torch.Generator()

    generator.manual_seed(seed)

    return generator


# ============================================================
# 11. CRÉATION DES DATALOADERS
# ============================================================

def create_dataloaders(
    train_dataset,
    val_dataset,
    test_dataset,
    batch_size=16,
    num_workers=0,
    seed=42
):

    pin_memory = torch.cuda.is_available()

    train_loader = DataLoader(
        train_dataset,
        batch_size=batch_size,
        shuffle=True,
        num_workers=num_workers,
        pin_memory=pin_memory,
        drop_last=False,
        worker_init_fn=seed_worker,
        generator=create_generator(seed)
    )

    val_loader = DataLoader(
        val_dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=pin_memory,
        drop_last=False,
        worker_init_fn=seed_worker,
        generator=create_generator(seed + 1)
    )

    test_loader = DataLoader(
        test_dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=pin_memory,
        drop_last=False,
        worker_init_fn=seed_worker,
        generator=create_generator(seed + 2)
    )

    return train_loader, val_loader, test_loader


# ============================================================
# 12. PIPELINE COMPLET DE PRÉPARATION
# ============================================================

def prepare_data(
    dataset_path,
    results_path,
    batch_size=None,
    num_workers=None,
    seed=None
):

    _, _, config = load_preprocessing_config(
        results_path
    )

    if batch_size is None:

        batch_size = config["batch_size"]

    if num_workers is None:

        num_workers = config["num_workers"]

    if seed is None:

        seed = config["seed"]

    # Initialisation des graines
    random.seed(seed)

    np.random.seed(seed)

    torch.manual_seed(seed)

    # Création des datasets
    train_dataset, val_dataset, test_dataset = (
        create_datasets(
            dataset_path,
            results_path
        )
    )

    # Création des DataLoaders
    train_loader, val_loader, test_loader = (
        create_dataloaders(
            train_dataset,
            val_dataset,
            test_dataset,
            batch_size=batch_size,
            num_workers=num_workers,
            seed=seed
        )
    )

    return train_loader, val_loader, test_loader
