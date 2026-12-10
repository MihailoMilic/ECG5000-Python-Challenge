
# ============================================================
# mlp_autoencoder.py
# ============================================================

import copy
import numpy as np
import torch
import torch.nn as nn

from torch.utils.data import DataLoader, TensorDataset

from config import (
    RANDOM_SEED,
    MAX_EPOCHS,
    EARLY_STOPPING_PATIENCE,
    MIN_DELTA,
)


# ============================================================
# 1. REPRODUCIBILITY AND DEVICE
# ============================================================

torch.manual_seed(RANDOM_SEED)
np.random.seed(RANDOM_SEED)

DEVICE = torch.device(
    "cuda" if torch.cuda.is_available() else "cpu"
)


# ============================================================
# 2. MLP AUTOENCODER ARCHITECTURE
# ============================================================

class MLPAutoencoder(nn.Module):

    def __init__(
        self,
        input_dim,
        hidden_layers,
        latent_dim,
    ):

        super().__init__()

        # ----------------------------------------------------
        # 2.1 Encoder
        # ----------------------------------------------------

        encoder_layers = []

        previous_dim = input_dim

        for hidden_dim in hidden_layers:

            encoder_layers.extend([
                nn.Linear(previous_dim, hidden_dim),
                nn.ReLU(),
            ])

            previous_dim = hidden_dim

        encoder_layers.append(
            nn.Linear(previous_dim, latent_dim)
        )

        self.encoder = nn.Sequential(*encoder_layers)

        # ----------------------------------------------------
        # 2.2 Decoder
        # ----------------------------------------------------

        decoder_layers = []

        previous_dim = latent_dim

        for hidden_dim in reversed(hidden_layers):

            decoder_layers.extend([
                nn.Linear(previous_dim, hidden_dim),
                nn.ReLU(),
            ])

            previous_dim = hidden_dim

        decoder_layers.append(
            nn.Linear(previous_dim, input_dim)
        )

        self.decoder = nn.Sequential(*decoder_layers)

    def forward(self, x):

        encoded = self.encoder(x)

        reconstructed = self.decoder(encoded)

        return reconstructed


# ============================================================
# 3. DATA PREPARATION
# ============================================================

def prepare_dataloader(
    X,
    batch_size,
    shuffle,
):

    X_tensor = torch.tensor(
        X,
        dtype=torch.float32,
    )

    dataset = TensorDataset(X_tensor)

    return DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=shuffle,
    )


# ============================================================
# 4. ANOMALY SCORE CALCULATION
# ============================================================

def calculate_anomaly_scores(
    model,
    X,
):

    model.eval()

    X_tensor = torch.tensor(
        X,
        dtype=torch.float32,
    ).to(DEVICE)

    with torch.no_grad():

        reconstructed = model(X_tensor)

        reconstruction_errors = torch.mean(
            (X_tensor - reconstructed) ** 2,
            dim=1,
        )

    return reconstruction_errors.cpu().numpy(), reconstructed.cpu().numpy()


# ============================================================
# 5. MODEL TRAINING
# ============================================================

def train_model(
    model,
    train_loader,
    val_loader,
    learning_rate,
    weight_decay,
    n_epochs=None,
):
    # With validation data: early stopping, up to MAX_EPOCHS, and the
    # weights from the best validation epoch are restored.
    # Without validation data (final retraining on all normals): train
    # for exactly n_epochs, the epoch count chosen in cross-validation.

    use_early_stopping = val_loader is not None

    if not use_early_stopping and n_epochs is None:
        raise ValueError(
            "Training without validation data needs n_epochs "
            "(the number of epochs chosen in cross-validation)."
        )

    max_epochs = MAX_EPOCHS if use_early_stopping else n_epochs

    criterion = nn.MSELoss()

    optimizer = torch.optim.Adam(
        model.parameters(),
        lr=learning_rate,
        weight_decay=weight_decay,
    )

    best_val_loss = float("inf")

    best_model_state = None

    best_epoch = max_epochs

    patience_counter = 0

    training_history = {
        "train_loss": [],
        "val_loss": [],
    }

    # --------------------------------------------------------
    # 5.1 Training loop
    # --------------------------------------------------------

    for epoch in range(max_epochs):

        model.train()

        train_losses = []

        for (X_batch,) in train_loader:

            X_batch = X_batch.to(DEVICE)

            optimizer.zero_grad()

            reconstructed = model(X_batch)

            loss = criterion(
                reconstructed,
                X_batch,
            )

            loss.backward()

            optimizer.step()

            train_losses.append(loss.item())

        mean_train_loss = np.mean(train_losses)

        training_history["train_loss"].append(
            mean_train_loss
        )

        # ----------------------------------------------------
        # 5.2 Validation loop
        # ----------------------------------------------------

        model.eval()

        val_losses = []

        with torch.no_grad():

            if val_loader is not None:
                
                for (X_batch,) in val_loader:

                    X_batch = X_batch.to(DEVICE)

                    reconstructed = model(X_batch)

                    loss = criterion(
                        reconstructed,
                        X_batch,
                    )

                    val_losses.append(loss.item())

        if len(val_losses) > 0:
            mean_val_loss = np.mean(val_losses)
        else:
            mean_val_loss = np.nan
            if use_early_stopping:
                print("WARNING: Validation set is empty.")

        training_history["val_loss"].append(
            mean_val_loss
        )

        if (epoch + 1) % 20 == 0:

            print(
                f"Epoch {epoch + 1}/{max_epochs} | "
                f"Train Loss: {mean_train_loss:.6f} | "
                f"Val Loss: {mean_val_loss:.6f}"
            )

        # ----------------------------------------------------
        # 5.3 Early stopping (only when validation data exists)
        # ----------------------------------------------------

        if not use_early_stopping:
            continue

        if mean_val_loss < best_val_loss - MIN_DELTA:

            best_val_loss = mean_val_loss

            best_model_state = copy.deepcopy(
                model.state_dict()
            )

            best_epoch = epoch + 1

            patience_counter = 0

        else:

            patience_counter += 1

        if patience_counter >= EARLY_STOPPING_PATIENCE:

            print(f"Early stopping at epoch {epoch + 1}")

            break

    if best_model_state is not None:

        model.load_state_dict(best_model_state)

    # Epoch whose weights are returned: the best validation epoch,
    # or n_epochs when training without validation data.
    training_history["best_epoch"] = best_epoch

    return model, training_history


# ============================================================
# 6. TRAIN AND EVALUATE MLP AUTOENCODER
# ============================================================

def train_and_evaluate_mlp(
    X_train=None,
    X_val_normal=None,
    X_val=None,
    config=None,
    model=None,
    X_test=None,
    predict_only=False,
):

    # --------------------------------------------------------
    # 6.1 Prediction-only mode
    # --------------------------------------------------------

    if predict_only:

        anomaly_scores, reconstructed = calculate_anomaly_scores(
            model=model,
            X=X_test,
        )

        return {
            "anomaly_scores": anomaly_scores,
            "reconstructed": reconstructed,
        }

    # --------------------------------------------------------
    # 6.2 Prepare data
    # --------------------------------------------------------

    input_dim = X_train.shape[1]

    train_loader = prepare_dataloader(
        X=X_train,
        batch_size=config["batch_size"],
        shuffle=True,
    )

    if X_val_normal is not None:
        val_loader = prepare_dataloader(
            X=X_val_normal,
            batch_size=config["batch_size"],
            shuffle=False,
        )
    else:
        val_loader = None

    # --------------------------------------------------------
    # 6.3 Initialize model
    # --------------------------------------------------------

    model = MLPAutoencoder(
        input_dim=input_dim,
        hidden_layers=config["hidden_layers"],
        latent_dim=config["latent_dim"],
    ).to(DEVICE)

    # --------------------------------------------------------
    # 6.4 Train model
    # --------------------------------------------------------

    model, training_history = train_model(
        model=model,
        train_loader=train_loader,
        val_loader=val_loader,
        learning_rate=config["learning_rate"],
        weight_decay=config["weight_decay"],
        n_epochs=config.get("n_epochs"),
    )

    # --------------------------------------------------------
    # 6.5 Calculate validation anomaly scores
    # --------------------------------------------------------

    if X_val is not None:

        anomaly_scores = calculate_anomaly_scores(
            model=model,
            X=X_val,
        )

        normal_val_scores = calculate_anomaly_scores(
            model=model,
            X=X_val_normal,
        )

    else:

        anomaly_scores = None
        normal_val_scores = None
        
    # --------------------------------------------------------
    # 6.6 Return results
    # --------------------------------------------------------

    return {
        "model": model,
        "anomaly_scores": anomaly_scores,
        "normal_val_scores": normal_val_scores,
        "training_history": training_history,
    }