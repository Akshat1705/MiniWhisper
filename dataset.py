import os
import re
import glob

import torch
import librosa
import numpy as np

from torch.utils.data import Dataset
from torch.nn.utils.rnn import pad_sequence

from tokenizer import Tokenizer
from config import *


def frequency_mask(
    mel,
    mask_param=8
):

    mel = mel.clone()

    freq_dim = mel.shape[1]

    f = np.random.randint(
        0,
        mask_param + 1
    )

    f0 = np.random.randint(
        0,
        max(
            1,
            freq_dim - f
        )
    )

    mel[
        :,
        f0:f0+f
    ] = 0

    return mel

def time_mask(
    mel,
    mask_param=15
):

    mel = mel.clone()

    time_dim = mel.shape[0]

    t = np.random.randint(
        0,
        mask_param + 1
    )

    t0 = np.random.randint(
        0,
        max(
            1,
            time_dim - t
        )
    )

    mel[
        t0:t0+t,
        :
    ] = 0

    return mel

def apply_specaugment(
    mel
):

    mel = frequency_mask(
        mel,
        FREQ_MASK_PARAM
    )

    mel = time_mask(
        mel,
        TIME_MASK_PARAM
    )

    return mel

class AN4Dataset(Dataset):

    def __init__(
        self,
        transcription_file,
        train=True
    ):

        self.train = train

        self.tokenizer = Tokenizer()

        self.audio_paths = []

        self.transcripts = []

        self.file_lookup = {}

        for wav_file in glob.glob(
            "an4/wav/**/*.wav",
            recursive=True
        ):

            file_id = os.path.basename(
                wav_file
            ).replace(
                ".wav",
                ""
            )

            self.file_lookup[
                file_id
            ] = wav_file

        with open(
            transcription_file,
            "r"
        ) as f:

            for line in f:

                text = line.split("(")[0]

                text = text.replace(
                    "<s>",
                    ""
                )

                text = text.replace(
                    "</s>",
                    ""
                )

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

                if file_id not in self.file_lookup:

                    continue

                self.audio_paths.append(
                    self.file_lookup[file_id]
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

        mel = mel.transpose(
            0,
            1
        )

        if self.train and USE_SPECAUGMENT:

            mel = apply_specaugment(
                mel
            )
        
        mel = (
            mel - mel.mean()
        ) / (
            mel.std() + 1e-5
        )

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