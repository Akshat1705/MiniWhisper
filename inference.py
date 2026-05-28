import torch

import librosa

import numpy as np

from model import MiniWhisper

from tokenizer import Tokenizer

from config import *


tokenizer = Tokenizer()

model = MiniWhisper().to(DEVICE)

model.load_state_dict(
    torch.load("mini_whisper.pth")
)

model.eval()

audio_path = "test.wav"

audio, sr = librosa.load(
    audio_path,
    sr=SAMPLE_RATE
)

mel = librosa.feature.melspectrogram(
    y=audio,
    sr=sr,
    n_mels=N_MELS
)

mel = librosa.power_to_db(
    mel,
    ref=np.max
)

mel = torch.tensor(
    mel
).float()

mel = mel.transpose(0,1)

mel = mel.unsqueeze(0)

mel = mel.to(DEVICE)

generated_tokens = [
    tokenizer.start_id
]

with torch.no_grad():

    for _ in range(MAX_TEXT_LENGTH):

        decoder_input = torch.tensor(
            [generated_tokens]
        ).to(DEVICE)

        outputs = model(
            mel,
            decoder_input
        )

        next_token = torch.argmax(
            outputs[0, -1]
        ).item()

        generated_tokens.append(
            next_token
        )

        if next_token == tokenizer.end_id:
            break

text = tokenizer.decode(
    generated_tokens
)

print("Prediction:")
print(text)