import torch

import torch.nn as nn

from config import *

from tokenizer import Tokenizer


class SpeechModel(nn.Module):

    def __init__(self):

        super().__init__()

        tokenizer = Tokenizer()

        vocab_size = len(tokenizer.vocab)

        self.cnn = nn.Sequential(

            nn.Conv1d(
                N_MELS,
                128,
                kernel_size=3,
                padding=1
            ),

            nn.ReLU(),

            nn.Conv1d(
                128,
                128,
                kernel_size=3,
                padding=1
            ),

            nn.ReLU()
        )

        encoder_layer = nn.TransformerEncoderLayer(
            d_model=D_MODEL,
            nhead=NHEAD,
            batch_first=True
        )

        self.transformer = nn.TransformerEncoder(
            encoder_layer,
            num_layers=NUM_LAYERS
        )

        self.classifier = nn.Linear(
            D_MODEL,
            vocab_size
        )

    def forward(self, x):

        print("Input:", x.shape)

        x = x.transpose(1, 2)

        print("After transpose:", x.shape)

        x = self.cnn(x)

        print("After CNN:", x.shape)

        x = x.transpose(1, 2)

        print("Before Transformer:", x.shape)

        x = self.transformer(x)

        print("After Transformer:", x.shape)

        x = self.classifier(x)

        print("After Classifier:", x.shape)

        return x