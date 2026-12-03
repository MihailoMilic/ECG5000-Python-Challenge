
# ============================================================
# cnn_autoencoder.py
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
# 2. CNN AUTOENCODER ARCHITECTURE
# ============================================================

class CNNAutoencoder(nn.Module):

    def __init__(
        self,
        input_length,
        channels,
        latent_dim,
        kernel_size,
    ):

        super().__init__()

        self.input_length = input_length

        padding = kernel_size // 2

        # ----------------------------------------------------
        # 2.1 Encoder
        # ----------------------------------------------------

        encoder_layers = []

        previous_channels = 1

        for channel in channels:

            encoder_layers.extend([
                nn.Conv1d(
                    in_channels=previous_channels,
                    out_channels=channel,
                    kernel_size=kernel_size,
                    padding=padding,
                ),
                nn.ReLU(),
                nn.MaxPool1d(
                    kernel_size=2,
                    ceil_mode=True,
                ),
            ])

            previous_channels = channel

        self.encoder_conv = nn.Sequential(
            *encoder_layers
        )

        # Calculate encoded feature dimensions
        with torch.no_grad():

            dummy_input = torch.zeros(
                1, 1, input_length
            )

            encoded = self.encoder_conv(dummy_input)

            self.encoded_shape = encoded.shape[1:]

            flattened_dim = encoded.numel()

        self.encoder_fc = nn.Linear(
            flattened_dim,
            latent_dim,
        )

        # ----------------------------------------------------
        # 2.2 Decoder
        # ----------------------------------------------------

        self.decoder_fc = nn.Linear(
            latent_dim,
            flattened_dim,
        )

        decoder_layers = []

        reversed_channels = list(reversed(channels))

        for i in range(len(reversed_channels)):

            in_channels = reversed_channels[i]

            if i < len(reversed_channels) - 1:
                out_channels = reversed_channels[i + 1]
            else:
                out_channels = 1

            decoder_layers.extend([
                nn.Conv1d(
                    in_channels=in_channels,
                    out_channels=out_channels,
                    kernel_size=kernel_size,
                    padding=padding,
                ),
            ])

            if i < len(reversed_channels) - 1:
                decoder_layers.append(nn.ReLU())

        self.decoder_conv = nn.Sequential(
            *decoder_layers
        )

    def forward(self, x):

        # Input shape: (batch_size, sequence_length)
        x = x.unsqueeze(1)

        # Encoder
        encoded = self.encoder_conv(x)

        encoded = encoded.flatten(start_dim=1)

        latent = self.encoder_fc(encoded)

        # Decoder
        decoded = self.decoder_fc(latent)

        decoded = decoded.view(
            -1,
            *self.encoded_shape,
        )

        # Upsampling
        for _ in range(len(self.encoder_conv) // 3):
            decoded = nn.functional.interpolate(
                decoded,
                scale_factor=2,
                mode="linear",
                align_corners=False,
            )

        decoded = self.decoder_conv(decoded)

        # Ensure original sequence length
        decoded = nn.functional.interpolate(
            decoded,
            size=self.input_length,
            mode="linear",
            align_corners=False,
        )

        return decoded.squeeze(1)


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

    return reconstruction_errors.cpu().numpy()


# ============================================================
# 5. MODEL TRAINING
# ============================================================

def train_model(
    model,
    train_loader,
    val_loader,
    learning_rate,
    weight_decay,
):

    criterion = nn.MSELoss()

    optimizer = torch.optim.Adam(
        model.parameters(),
        lr=learning_rate,
        weight_decay=weight_decay,
    )

    best_val_loss = float("inf")

    best_model_state = None

    patience_counter = 0

    training_history = {
        "train_loss": [],
        "val_loss": [],
    }

    # --------------------------------------------------------
    # 5.1 Training loop
    # --------------------------------------------------------

    for epoch in range(MAX_EPOCHS):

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
            print("WARNING: Validation set is empty.")

        training_history["val_loss"].append(
            mean_val_loss
        )

        # ----------------------------------------------------
        # 5.3 Early stopping
        # ----------------------------------------------------

        if mean_val_loss < best_val_loss - MIN_DELTA:

            best_val_loss = mean_val_loss

            best_model_state = copy.deepcopy(
                model.state_dict()
            )

            patience_counter = 0

        else:

            patience_counter += 1

        if (epoch + 1) % 20 == 0:

            print(
                f"Epoch {epoch + 1}/{MAX_EPOCHS} | "
                f"Train Loss: {mean_train_loss:.6f} | "
                f"Val Loss: {mean_val_loss:.6f}"
            )

        if patience_counter >= EARLY_STOPPING_PATIENCE:

            print(f"Early stopping at epoch {epoch + 1}")

            break

    if best_model_state is not None:

        model.load_state_dict(best_model_state)

    return model, training_history


# ============================================================
# 6. TRAIN AND EVALUATE CNN AUTOENCODER
# ============================================================

def train_and_evaluate_cnn(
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

        anomaly_scores = calculate_anomaly_scores(
            model=model,
            X=X_test,
        )

        return {
            "anomaly_scores": anomaly_scores,
        }

    # --------------------------------------------------------
    # 6.2 Prepare data
    # --------------------------------------------------------

    X_train = np.asarray(
        X_train,
        dtype=np.float32,
    )

    if X_val_normal is not None:
        X_val_normal = np.asarray(
            X_val_normal,
            dtype=np.float32,
        )

    input_length = X_train.shape[1]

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

    model = CNNAutoencoder(
        input_length=input_length,
        channels=config["channels"],
        latent_dim=config["latent_dim"],
        kernel_size=config["kernel_size"],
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


# ============================================================
# 7. EXECUTION
# ============================================================

if __name__ == "__main__":

    print("CNN Autoencoder module loaded.")
    print("Device:", DEVICE)
