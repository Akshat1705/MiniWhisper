import torch

import torch.nn as nn

from config import *

from tokenizer import Tokenizer


class MiniWhisper(nn.Module):

    def __init__(self):

        super().__init__()

        tokenizer = Tokenizer()

        vocab_size = len(
            tokenizer.vocab
        )

        self.cnn = nn.Sequential(

            nn.Conv1d(
                N_MELS,
                D_MODEL,
                kernel_size=3,
                padding=1
            ),

            nn.ReLU(),

            nn.Conv1d(
                D_MODEL,
                D_MODEL,
                kernel_size=3,
                padding=1
            ),

            nn.ReLU()
        )

        self.embedding = nn.Embedding(
            vocab_size,
            D_MODEL
        )

        self.pos_embedding = nn.Embedding(
            MAX_TEXT_LENGTH,
            D_MODEL
        )

        self.transformer = nn.Transformer(
            d_model=D_MODEL,
            nhead=NHEAD,
            num_encoder_layers=NUM_ENCODER_LAYERS,
            num_decoder_layers=NUM_DECODER_LAYERS,
            batch_first=True
        )

        self.classifier = nn.Linear(
            D_MODEL,
            vocab_size
        )

    def generate_mask(self, size):

        mask = torch.triu(
            torch.ones(size, size),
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

        print("Input:", src.shape)

        src = src.transpose(1, 2)

        src = self.cnn(src)

        src = src.transpose(1, 2)

        print("Encoder input:", src.shape)

        positions = torch.arange(
            0,
            tgt.shape[1]
        ).unsqueeze(0).to(DEVICE)

        tgt = self.embedding(tgt)

        tgt = tgt + self.pos_embedding(
            positions
        )

        print("Decoder input:", tgt.shape)

        tgt_mask = self.generate_mask(
            tgt.shape[1]
        )

        output = self.transformer(
            src=src,
            tgt=tgt,
            tgt_mask=tgt_mask
        )

        print("Transformer output:", output.shape)

        output = self.classifier(
            output
        )

        print("Final output:", output.shape)

        return output