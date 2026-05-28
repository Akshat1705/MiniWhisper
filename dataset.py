import os

import re

import torch

import librosa

import numpy as np

from torch.utils.data import Dataset

from torch.nn.utils.rnn import pad_sequence

from tokenizer import Tokenizer

from config import *


class AN4Dataset(Dataset):

    def __init__(
        self,
        transcription_file,
        audio_dir
    ):

        self.audio_dir = audio_dir

        self.tokenizer = Tokenizer()

        self.audio_paths = []

        self.transcripts = []

        with open(transcription_file, "r") as f:

            for line in f:

                text = line.split("(")[0]

                text = text.replace("<s>", "")

                text = text.replace("</s>", "")

                text = text.lower().strip()

                text = re.sub(
                    r"[^a-zA-Z ']",
                    "",
                    text
                )

                file_id = line.split("(")[1]

                file_id = file_id.replace(
                    ")",
                    ""
                ).strip()

                audio_path = os.path.join(
                    audio_dir,
                    file_id + ".wav"
                )

                self.audio_paths.append(
                    audio_path
                )

                self.transcripts.append(
                    text
                )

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

        mel = torch.tensor(
            mel
        ).float()

        mel = mel.transpose(0, 1)

        text_tokens = self.tokenizer.encode(
            text
        )

        decoder_input = [
            self.tokenizer.start_id
        ] + text_tokens

        decoder_target = text_tokens + [
            self.tokenizer.end_id
        ]

        decoder_input = torch.tensor(
            decoder_input
        )

        decoder_target = torch.tensor(
            decoder_target
        )

        return (
            mel,
            decoder_input,
            decoder_target
        )


def collate_fn(batch):

    spectrograms = []

    decoder_inputs = []

    decoder_targets = []

    input_lengths = []

    for (
        spec,
        dec_input,
        dec_target
    ) in batch:

        spectrograms.append(spec)

        decoder_inputs.append(
            dec_input
        )

        decoder_targets.append(
            dec_target
        )

        input_lengths.append(
            spec.shape[0]
        )

    spectrograms = pad_sequence(
        spectrograms,
        batch_first=True
    )

    decoder_inputs = pad_sequence(
        decoder_inputs,
        batch_first=True,
        padding_value=0
    )

    decoder_targets = pad_sequence(
        decoder_targets,
        batch_first=True,
        padding_value=0
    )

    return (
        spectrograms,
        decoder_inputs,
        decoder_targets
    )