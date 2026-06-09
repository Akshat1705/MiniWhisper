import math

import torch
import torch.nn as nn

from config import *
from tokenizer import Tokenizer


class PositionalEncoding(nn.Module):

    def __init__(
        self,
        d_model,
        max_len=5000
    ):

        super().__init__()

        pe = torch.zeros(
            max_len,
            d_model
        )

        position = torch.arange(
            0,
            max_len
        ).unsqueeze(1)

        div_term = torch.exp(
            torch.arange(
                0,
                d_model,
                2
            )
            *
            (
                -math.log(10000.0)
                / d_model
            )
        )

        pe[:, 0::2] = torch.sin(
            position * div_term
        )

        pe[:, 1::2] = torch.cos(
            position * div_term
        )

        pe = pe.unsqueeze(0)

        self.register_buffer(
            "pe",
            pe
        )

    def forward(
        self,
        x
    ):

        return (
            x
            +
            self.pe[
                :,
                :x.size(1)
            ]
        )


class MiniWhisper(nn.Module):

    def __init__(self):

        super().__init__()

        tokenizer = Tokenizer()

        vocab_size = len(
            tokenizer.vocab
        )

        self.conv1 = nn.Conv1d(
            N_MELS,
            D_MODEL,
            kernel_size=3,
            padding=1
        )

        self.conv2 = nn.Conv1d(
            D_MODEL,
            D_MODEL,
            kernel_size=3,
            stride=2,
            padding=1
        )

        self.relu = nn.ReLU()

        self.dropout = nn.Dropout(
            DROPOUT
        )

        self.token_embedding = nn.Embedding(
            vocab_size,
            D_MODEL
        )

        self.encoder_pos = PositionalEncoding(
            D_MODEL
        )

        self.decoder_pos = PositionalEncoding(
            D_MODEL
        )

        self.transformer = nn.Transformer(
            d_model=D_MODEL,
            nhead=NHEAD,
            num_encoder_layers=NUM_ENCODER_LAYERS,
            num_decoder_layers=NUM_DECODER_LAYERS,
            dropout=DROPOUT,
            batch_first=True
        )

        self.classifier = nn.Linear(
            D_MODEL,
            vocab_size
        )

    def generate_mask(
        self,
        size
    ):

        mask = torch.triu(
            torch.ones(
                size,
                size
            ),
            diagonal=1
        )

        mask = mask.masked_fill(
            mask == 1,
            float("-inf")
        )

        return mask.to(DEVICE)

    def forward(
        self,
        src,
        tgt
    ):

        # -------------------------
        # Audio Encoder
        # -------------------------

        src = src.transpose(
            1,
            2
        )

        src = self.relu(
            self.conv1(src)
        )

        src = self.relu(
            self.conv2(src)
        )

        src = src.transpose(
            1,
            2
        )

        src = self.encoder_pos(
            src
        )

        src = self.dropout(
            src
        )

        # -------------------------
        # Text Decoder
        # -------------------------

        tgt = self.token_embedding(
            tgt
        )

        tgt = self.decoder_pos(
            tgt
        )

        tgt = self.dropout(
            tgt
        )

        tgt_mask = self.generate_mask(
            tgt.shape[1]
        )

        output = self.transformer(
            src=src,
            tgt=tgt,
            tgt_mask=tgt_mask
        )

        output = self.classifier(
            output
        )

        return output