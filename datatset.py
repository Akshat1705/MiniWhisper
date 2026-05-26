import os

import torch

import librosa

import numpy as np

from torch.utils.data import Dataset

from torch.nn.utils.rnn import pad_sequence

from tokenizer import Tokenizer

from config import *


class SpeechDataset(Dataset):

    def __init__(self, audio_paths, transcripts):

        self.audio_paths = audio_paths

        self.transcripts = transcripts

        self.tokenizer = Tokenizer()

    def __len__(self):

        return len(self.audio_paths)

    def __getitem__(self, idx):

        audio_path = self.audio_paths[idx]

        text = self.transcripts[idx]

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

        tokens = torch.tensor(
            self.tokenizer.encode(text)
        )

        return mel, tokens


def collate_fn(batch):

    spectrograms = []

    labels = []

    input_lengths = []

    label_lengths = []

    for spec, label in batch:

        spectrograms.append(spec)

        labels.append(label)

        input_lengths.append(spec.shape[0])

        label_lengths.append(len(label))

    spectrograms = pad_sequence(
        spectrograms,
        batch_first=True
    )

    labels = pad_sequence(
        labels,
        batch_first=True
    )

    return (
        spectrograms,
        labels,
        torch.tensor(input_lengths),
        torch.tensor(label_lengths)
    )