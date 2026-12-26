
# ==========================================================
# Projet : Urban Change Detection
# Modèle : Siamese CNN
# Fichier : train.py
# Description : Processus complet d'entraînement
# ==========================================================

import os
import time
import random

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

import torch
import torch.nn as nn
import torch.optim as optim

from model import SiameseCNN


# ==========================================================
# 1. Configuration des hyperparamètres
# ==========================================================

CONFIG = {
    "image_size": 256,
    "batch_size": 16,
    "learning_rate": 1e-3,
    "num_epochs": 50,
    "patience": 10,
    "min_delta": 1e-4,
    "threshold": 0.5,
    "optimizer": "Adam",
    "loss_function": "BCEWithLogitsLoss",
    "seeds": [42, 123, 2026]
}


# ==========================================================
# 2. Reproductibilité
# ==========================================================

def set_seed(seed=42):

    random.seed(seed)

    np.random.seed(seed)

    torch.manual_seed(seed)

    if torch.cuda.is_available():

        torch.cuda.manual_seed(seed)

        torch.cuda.manual_seed_all(seed)

    torch.backends.cudnn.deterministic = True

    torch.backends.cudnn.benchmark = False


# ==========================================================
# 3. Préparation des batches
# ==========================================================

def prepare_batch(batch, device):

    t1, t2, mask = batch

    t1 = t1.to(device).float()

    t2 = t2.to(device).float()

    mask = mask.to(device).float()

    # Adaptation des dimensions du masque
    if mask.ndim == 3:

        mask = mask.unsqueeze(1)

    # Vérification des valeurs du masque
    if not torch.all((mask == 0) | (mask == 1)):

        raise ValueError(
            "Les masques doivent contenir uniquement 0 et 1."
        )

    return t1, t2, mask


# ==========================================================
# 4. Boucle d'entraînement
# ==========================================================

def train_one_epoch(model, train_loader, criterion,
                    optimizer, device):

    model.train()

    running_loss = 0.0

    total_samples = 0

    for batch in train_loader:

        # Préparation des données
        t1, t2, mask = prepare_batch(batch, device)

        # Réinitialisation des gradients
        optimizer.zero_grad()

        # Propagation avant
        logits = model(t1, t2)

        # Vérification des dimensions
        if logits.shape != mask.shape:

            raise ValueError(
                "Dimensions incompatibles entre "
                "les prédictions et les masques."
            )

        # Calcul de la perte
        loss = criterion(logits, mask)

        if not torch.isfinite(loss):

            raise ValueError(
                "La perte contient NaN ou Inf."
            )

        # Rétropropagation
        loss.backward()

        # Mise à jour des poids
        optimizer.step()

        # Accumulation de la perte
        batch_size = t1.size(0)

        running_loss += loss.item() * batch_size

        total_samples += batch_size

    if total_samples == 0:

        raise ValueError(
            "Le DataLoader d'entraînement est vide."
        )

    return running_loss / total_samples


# ==========================================================
# 5. Boucle de validation
# ==========================================================

def validate_one_epoch(model, val_loader,
                       criterion, device):

    model.eval()

    running_loss = 0.0

    total_samples = 0

    with torch.no_grad():

        for batch in val_loader:

            # Préparation des données
            t1, t2, mask = prepare_batch(batch, device)

            # Propagation avant
            logits = model(t1, t2)

            # Vérification des dimensions
            if logits.shape != mask.shape:

                raise ValueError(
                    "Dimensions incompatibles entre "
                    "les prédictions et les masques."
                )

            # Calcul de la perte
            loss = criterion(logits, mask)

            if not torch.isfinite(loss):

                raise ValueError(
                    "La perte contient NaN ou Inf."
                )

            batch_size = t1.size(0)

            running_loss += loss.item() * batch_size

            total_samples += batch_size

    if total_samples == 0:

        raise ValueError(
            "Le DataLoader de validation est vide."
        )

    return running_loss / total_samples


# ==========================================================
# 6. Early Stopping
# ==========================================================

class EarlyStopping:

    def __init__(self, patience=10, min_delta=1e-4):

        self.patience = patience

        self.min_delta = min_delta

        self.best_loss = float("inf")

        self.counter = 0

        self.early_stop = False

    def __call__(self, val_loss):

        if val_loss < self.best_loss - self.min_delta:

            self.best_loss = val_loss

            self.counter = 0

        else:

            self.counter += 1

            if self.counter >= self.patience:

                self.early_stop = True

        return self.early_stop


# ==========================================================
# 7. Sauvegarde du meilleur modèle
# ==========================================================

def save_checkpoint(model, optimizer, epoch,
                    train_loss, val_loss, seed,
                    save_path):

    directory = os.path.dirname(save_path)

    if directory:

        os.makedirs(directory, exist_ok=True)

    checkpoint = {

        "epoch": epoch,

        "seed": seed,

        "model_state_dict": model.state_dict(),

        "optimizer_state_dict": optimizer.state_dict(),

        "train_loss": train_loss,

        "val_loss": val_loss
    }

    torch.save(checkpoint, save_path)

    print(
        f"Meilleur modèle sauvegardé | "
        f"Epoch : {epoch} | "
        f"Val Loss : {val_loss:.4f}"
    )


# ==========================================================
# 8. Restauration du meilleur modèle
# ==========================================================

def load_checkpoint(model, checkpoint_path, device):

    checkpoint = torch.load(
        checkpoint_path,
        map_location=device,
        weights_only=True
    )

    model.load_state_dict(
        checkpoint["model_state_dict"]
    )

    model = model.to(device)

    model.eval()

    print("Modèle restauré avec succès !")

    print("Epoch :", checkpoint["epoch"])

    print("Graine :", checkpoint["seed"])

    print("Validation Loss :", checkpoint["val_loss"])

    return model, checkpoint


# ==========================================================
# 9. Initialisation de l'historique
# ==========================================================

def initialize_history():

    return {
        "epoch": [],
        "train_loss": [],
        "val_loss": [],
        "epoch_time": []
    }


# ==========================================================
# 10. Mise à jour de l'historique
# ==========================================================

def update_history(history, epoch, train_loss,
                   val_loss, epoch_time):

    history["epoch"].append(epoch)

    history["train_loss"].append(train_loss)

    history["val_loss"].append(val_loss)

    history["epoch_time"].append(epoch_time)

    return history


# ==========================================================
# 11. Sauvegarde de l'historique
# ==========================================================

def save_history(history, save_path):

    directory = os.path.dirname(save_path)

    if directory:

        os.makedirs(directory, exist_ok=True)

    df = pd.DataFrame(history)

    df.to_csv(save_path, index=False)

    return df


# ==========================================================
# 12. Visualisation des courbes
# ==========================================================

def plot_training_history(history, save_path=None):

    if len(history["epoch"]) == 0:

        raise ValueError("L'historique est vide.")

    plt.figure(figsize=(10, 6))

    plt.plot(
        history["epoch"],
        history["train_loss"],
        label="Perte d'entraînement",
        color="blue",
        linewidth=2
    )

    plt.plot(
        history["epoch"],
        history["val_loss"],
        label="Perte de validation",
        color="orange",
        linewidth=2
    )

    best_index = np.argmin(history["val_loss"])

    best_epoch = history["epoch"][best_index]

    plt.axvline(
        x=best_epoch,
        color="green",
        linestyle="--",
        label=f"Meilleure epoch : {best_epoch}"
    )

    plt.title("Courbes d'apprentissage - Siamese CNN")

    plt.xlabel("Epoch")

    plt.ylabel("Fonction de perte")

    plt.legend()

    plt.grid(alpha=0.3)

    plt.tight_layout()

    if save_path is not None:

        directory = os.path.dirname(save_path)

        if directory:

            os.makedirs(directory, exist_ok=True)

        plt.savefig(
            save_path,
            dpi=300,
            bbox_inches="tight"
        )

    plt.show()

    plt.close()


# ==========================================================
# 13. Fonction principale d'entraînement
# ==========================================================

def train_model(train_loader, val_loader,
                config, device, seed, output_dir):

    if config["num_epochs"] < 1:

        raise ValueError(
            "Le nombre d'epochs doit être positif."
        )

    # Initialisation de la graine
    set_seed(seed)

    # Initialisation du modèle
    model = SiameseCNN().to(device)

    # Fonction de perte
    criterion = nn.BCEWithLogitsLoss()

    # Optimiseur
    optimizer = optim.Adam(
        model.parameters(),
        lr=config["learning_rate"]
    )

    # Early Stopping
    early_stopping = EarlyStopping(
        patience=config["patience"],
        min_delta=config["min_delta"]
    )

    # Historique
    history = initialize_history()

    best_val_loss = float("inf")

    # Chemins de sauvegarde
    checkpoint_path = os.path.join(
        output_dir,
        "checkpoints",
        f"best_model_seed_{seed}.pth"
    )

    history_path = os.path.join(
        output_dir,
        "history",
        f"history_seed_{seed}.csv"
    )

    figure_path = os.path.join(
        output_dir,
        "figures",
        f"learning_curves_seed_{seed}.png"
    )

    print("=" * 60)

    print("ENTRAÎNEMENT DU SIAMESE CNN")

    print("Graine :", seed)

    print("Périphérique :", device)

    print("=" * 60)

    # Boucle principale
    for epoch in range(1, config["num_epochs"] + 1):

        start_time = time.time()

        # Entraînement
        train_loss = train_one_epoch(
            model,
            train_loader,
            criterion,
            optimizer,
            device
        )

        # Validation
        val_loss = validate_one_epoch(
            model,
            val_loader,
            criterion,
            device
        )

        # Temps d'exécution
        epoch_time = time.time() - start_time

        # Mise à jour de l'historique
        update_history(
            history,
            epoch,
            train_loss,
            val_loss,
            epoch_time
        )

        # Affichage
        print(
            f"Epoch [{epoch}/{config['num_epochs']}] | "
            f"Train Loss : {train_loss:.4f} | "
            f"Val Loss : {val_loss:.4f} | "
            f"Temps : {epoch_time:.2f}s"
        )

        # Sauvegarde du meilleur modèle
        if val_loss < best_val_loss:

            best_val_loss = val_loss

            save_checkpoint(
                model,
                optimizer,
                epoch,
                train_loss,
                val_loss,
                seed,
                checkpoint_path
            )

        # Sauvegarde de l'historique
        save_history(history, history_path)

        # Vérification de l'Early Stopping
        if early_stopping(val_loss):

            print("\nEarly Stopping déclenché !")

            print("Arrêt à l'epoch :", epoch)

            break

    # Restauration du meilleur modèle
    model, checkpoint = load_checkpoint(
        model,
        checkpoint_path,
        device
    )

    # Génération des courbes
    plot_training_history(
        history,
        save_path=figure_path
    )

    # Résumé final
    print("\n" + "=" * 60)

    print("ENTRAÎNEMENT TERMINÉ")

    print("Graine :", seed)

    print("Meilleure epoch :", checkpoint["epoch"])

    print("Meilleure Val Loss :", best_val_loss)

    print("Checkpoint :", checkpoint_path)

    print("=" * 60)

    return model, history, checkpoint
