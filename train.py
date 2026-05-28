import torch

import torch.nn as nn

from torch.utils.data import DataLoader

from dataset import (
    AN4Dataset,
    collate_fn
)

from model import MiniWhisper

from tokenizer import Tokenizer

from config import *


dataset = AN4Dataset(
    transcription_file="an4/etc/an4_train.transcription",
    audio_dir="an4/wav_converted"
)

loader = DataLoader(
    dataset,
    batch_size=BATCH_SIZE,
    shuffle=True,
    collate_fn=collate_fn
)

tokenizer = Tokenizer()

model = MiniWhisper().to(DEVICE)

optimizer = torch.optim.Adam(
    model.parameters(),
    lr=LEARNING_RATE
)

criterion = nn.CrossEntropyLoss(
    ignore_index=tokenizer.pad_id
)

for epoch in range(EPOCHS):

    model.train()

    total_loss = 0

    for (
        spectrograms,
        decoder_inputs,
        decoder_targets
    ) in loader:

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

        loss.backward()

        optimizer.step()

        total_loss += loss.item()

    print(
        f"Epoch {epoch+1} Loss: {total_loss}"
    )

torch.save(
    model.state_dict(),
    "mini_whisper.pth"
)