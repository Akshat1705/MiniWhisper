import torch
import torch.nn as nn

from torch.utils.data import (
    DataLoader,
    random_split
)

from torch.cuda.amp import (
    autocast,
    GradScaler
)

from dataset import (
    AN4Dataset,
    collate_fn
)

from model import MiniWhisper
from tokenizer import Tokenizer
from config import *


# =====================================================
# Dataset
# =====================================================

dataset = AN4Dataset(
    transcription_file="an4/etc/an4_train.transcription",
    train=True
)

train_size = int(
    0.9 * len(dataset)
)

val_size = len(dataset) - train_size

train_dataset, val_dataset = random_split(
    dataset,
    [train_size, val_size]
)

train_loader = DataLoader(
    train_dataset,
    batch_size=BATCH_SIZE,
    shuffle=True,
    collate_fn=collate_fn
)

val_loader = DataLoader(
    val_dataset,
    batch_size=BATCH_SIZE,
    shuffle=False,
    collate_fn=collate_fn
)

print(f"Train samples: {len(train_dataset)}")
print(f"Validation samples: {len(val_dataset)}")


# =====================================================
# Model
# =====================================================

tokenizer = Tokenizer()

model = MiniWhisper().to(
    DEVICE
)

optimizer = torch.optim.AdamW(
    model.parameters(),
    lr=LEARNING_RATE,
    weight_decay=1e-4
)

scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
    optimizer,
    mode="min",
    factor=0.5,
    patience=3
)

criterion = nn.CrossEntropyLoss(
    ignore_index=tokenizer.pad_id,
    label_smoothing=0.1
)

scaler = GradScaler()

best_val_loss = float("inf")


# =====================================================
# Training Loop
# =====================================================

for epoch in range(EPOCHS):

    # ---------------------------------------------
    # Training
    # ---------------------------------------------

    model.train()

    train_loss = 0

    for (
        spectrograms,
        decoder_inputs,
        decoder_targets
    ) in train_loader:

        spectrograms = spectrograms.to(
            DEVICE
        )

        decoder_inputs = decoder_inputs.to(
            DEVICE
        )

        decoder_targets = decoder_targets.to(
            DEVICE
        )

        optimizer.zero_grad()

        with autocast():

            outputs = model(
                spectrograms,
                decoder_inputs
            )

            outputs = outputs.reshape(
                -1,
                outputs.shape[-1]
            )

            decoder_targets = decoder_targets.reshape(
                -1
            )

            loss = criterion(
                outputs,
                decoder_targets
            )

        scaler.scale(
            loss
        ).backward()

        scaler.step(
            optimizer
        )

        scaler.update()

        train_loss += loss.item()

    train_loss /= len(
        train_loader
    )

    # ---------------------------------------------
    # Validation
    # ---------------------------------------------

    model.eval()

    val_loss = 0

    with torch.no_grad():

        for (
            spectrograms,
            decoder_inputs,
            decoder_targets
        ) in val_loader:

            spectrograms = spectrograms.to(
                DEVICE
            )

            decoder_inputs = decoder_inputs.to(
                DEVICE
            )

            decoder_targets = decoder_targets.to(
                DEVICE
            )

            outputs = model(
                spectrograms,
                decoder_inputs
            )

            outputs = outputs.reshape(
                -1,
                outputs.shape[-1]
            )

            decoder_targets = decoder_targets.reshape(
                -1
            )

            loss = criterion(
                outputs,
                decoder_targets
            )

            val_loss += loss.item()

    val_loss /= len(
        val_loader
    )

    # ---------------------------------------------
    # Scheduler
    # ---------------------------------------------

    scheduler.step(
        val_loss
    )

    # ---------------------------------------------
    # Logging
    # ---------------------------------------------

    current_lr = optimizer.param_groups[0]["lr"]

    print(
        f"Epoch [{epoch+1}/{EPOCHS}] | "
        f"Train Loss: {train_loss:.4f} | "
        f"Val Loss: {val_loss:.4f} | "
        f"LR: {current_lr:.6f}"
    )

    # ---------------------------------------------
    # Save Best Model
    # ---------------------------------------------

    if val_loss < best_val_loss:

        best_val_loss = val_loss

        torch.save(
            {
                "epoch": epoch,
                "model_state_dict":
                    model.state_dict(),
                "optimizer_state_dict":
                    optimizer.state_dict(),
                "val_loss":
                    val_loss
            },
            "mini_whisper_best.pth"
        )

        print(
            "Best model saved!"
        )


print("\nTraining Finished!")