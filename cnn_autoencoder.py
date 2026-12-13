
# ============================================================
# cnn_autoencoder.py
# ============================================================

import copy
import numpy as np
import torch
import torch.nn as nn

from config import (
    RANDOM_SEED,
    MAX_EPOCHS,
    EARLY_STOPPING_PATIENCE,
    MIN_DELTA,
)

from mlp_autoencoder import (
    prepare_dataloader, 
    calculate_anomaly_scores,
    train_model,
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
        input_dim,
        channels,
        latent_dim,
        kernel_size,
    ):
        super().__init__()
        self.input_dim = input_dim
        padding = kernel_size // 2

        # ----------------------------------------------------
        # 2.1 Encoder
        # ----------------------------------------------------

        encoder_layers = []
        previous_channels = 1

        for channel in channels:    # Example: [16, 32, 64]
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
            dummy_input = torch.zeros(1, 1, input_dim)
            encoded = self.encoder_conv(dummy_input)
            self.encoded_shape = encoded.shape[1:]
            flattened_dim = encoded.numel()

        # Fully connected layer
        self.encoder_fc = nn.Linear(
            flattened_dim,
            latent_dim,
        )

        # ----------------------------------------------------
        # 2.2 Decoder
        # ----------------------------------------------------

        # Fully connected layer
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
        # Conv1d expects input shape (batch, channels, length)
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
            size=self.input_dim,
            mode="linear",
            align_corners=False,
        )

        return decoded.squeeze(1)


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

    model = CNNAutoencoder(
        input_dim=input_dim,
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
