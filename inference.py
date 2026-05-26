import torch

import librosa

import numpy as np

from model import SpeechModel

from tokenizer import Tokenizer

from config import *


tokenizer = Tokenizer()

model = SpeechModel().to(DEVICE)

model.load_state_dict(
    torch.load("stt_model.pth")
)

model.eval()


audio_path = "samples/sample1.wav"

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

mel = torch.tensor(mel).float()

mel = mel.transpose(0, 1)

mel = mel.unsqueeze(0)

mel = mel.to(DEVICE)

with torch.no_grad():

    outputs = model(mel)

    predictions = torch.argmax(
        outputs,
        dim=-1
    )

tokens = predictions[0].cpu().numpy()

text = tokenizer.decode(tokens)

print("Prediction:")
print(text)