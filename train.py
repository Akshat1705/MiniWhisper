import torch

import torch.nn as nn

from torch.utils.data import DataLoader

from dataset import SpeechDataset, collate_fn

from model import SpeechModel

from tokenizer import Tokenizer

from config import *


audio_paths = [
    "samples/sample1.wav",
    "samples/sample2.wav"
]

transcripts = [
    "hello world",
    "speech recognition"
]


dataset = SpeechDataset(
    audio_paths,
    transcripts
)

loader = DataLoader(
    dataset,
    batch_size=BATCH_SIZE,
    shuffle=True,
    collate_fn=collate_fn
)

tokenizer = Tokenizer()

model = SpeechModel().to(DEVICE)

optimizer = torch.optim.Adam(
    model.parameters(),
    lr=LEARNING_RATE
)

criterion = nn.CTCLoss(blank=0)


for epoch in range(EPOCHS):

    print(f"Epoch {epoch+1}")

    model.train()

    total_loss = 0

    for spectrograms, labels, input_lengths, label_lengths in loader:

        spectrograms = spectrograms.to(DEVICE)

        labels = labels.to(DEVICE)

        optimizer.zero_grad()

        outputs = model(spectrograms)

        log_probs = outputs.log_softmax(2)

        print("After log_softmax:", log_probs.shape)

        log_probs = log_probs.permute(1, 0, 2)

        print("After permute:", log_probs.shape)

        loss = criterion(
            log_probs,
            labels,
            input_lengths,
            label_lengths
        )

        print("Loss:", loss.item())

        loss.backward()

        optimizer.step()

        total_loss += loss.item()

    print("Total Loss:", total_loss)

torch.save(
    model.state_dict(),
    "stt_model.pth"
)