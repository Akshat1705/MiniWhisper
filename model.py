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


class ConformerConvModule(
    nn.Module
):

    def __init__(
        self,
        d_model,
        kernel_size=31
    ):

        super().__init__()

        self.layer_norm = nn.LayerNorm(
            d_model
        )

        self.pointwise_conv1 = nn.Conv1d(
            d_model,
            2 * d_model,
            kernel_size=1
        )

        self.glu = nn.GLU(
            dim=1
        )

        self.depthwise_conv = nn.Conv1d(
            d_model,
            d_model,
            kernel_size=kernel_size,
            padding=kernel_size // 2,
            groups=d_model
        )

        self.batch_norm = nn.BatchNorm1d(
            d_model
        )

        self.activation = nn.SiLU()

        self.pointwise_conv2 = nn.Conv1d(
            d_model,
            d_model,
            kernel_size=1
        )

    def forward(
        self,
        x
    ):

        residual = x

        x = self.layer_norm(x)

        x = x.transpose(
            1,
            2
        )

        x = self.pointwise_conv1(x)

        x = self.glu(x)

        x = self.depthwise_conv(x)

        x = self.batch_norm(x)

        x = self.activation(x)

        x = self.pointwise_conv2(x)

        x = x.transpose(
            1,
            2
        )

        return x + residual
    
class FeedForwardModule(
    nn.Module
):

    def __init__(
        self,
        d_model,
        ff_dim
    ):

        super().__init__()

        self.net = nn.Sequential(

            nn.LayerNorm(
                d_model
            ),

            nn.Linear(
                d_model,
                ff_dim
            ),

            nn.SiLU(),

            nn.Dropout(
                DROPOUT
            ),

            nn.Linear(
                ff_dim,
                d_model
            ),

            nn.Dropout(
                DROPOUT
            )
        )

    def forward(
        self,
        x
    ):

        return (
            0.5 *
            self.net(x)
        )

class ConformerBlock(
    nn.Module
):

    def __init__(
        self,
        d_model,
        nhead,
        ff_dim
    ):

        super().__init__()

        self.ffn1 = FeedForwardModule(
            d_model,
            ff_dim
        )

        self.attention_norm = nn.LayerNorm(
            d_model
        )

        self.attention = nn.MultiheadAttention(
            embed_dim=d_model,
            num_heads=nhead,
            dropout=DROPOUT,
            batch_first=True
        )

        self.conv_module = ConformerConvModule(
            d_model,
            CONFORMER_KERNEL_SIZE
        )

        self.ffn2 = FeedForwardModule(
            d_model,
            ff_dim
        )

        self.final_norm = nn.LayerNorm(
            d_model
        )

    def forward(
        self,
        x
    ):

        x = x + self.ffn1(x)

        attn_input = self.attention_norm(x)

        attn_output, _ = self.attention(
            attn_input,
            attn_input,
            attn_input
        )

        x = x + attn_output

        x = self.conv_module(x)

        x = x + self.ffn2(x)

        x = self.final_norm(x)

        return x
    
class ConformerEncoder(
    nn.Module
):

    def __init__(self):

        super().__init__()

        self.layers = nn.ModuleList(

            [
                ConformerBlock(
                    D_MODEL,
                    NHEAD,
                    CONFORMER_FFN_DIM
                )
                for _ in range(
                    NUM_CONFORMER_LAYERS
                )
            ]
        )

    def forward(
        self,
        x
    ):

        for layer in self.layers:

            x = layer(x)

        return x
    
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

        self.encoder_pos = PositionalEncoding(
            D_MODEL
        )

        self.decoder_pos = PositionalEncoding(
            D_MODEL
        )

        self.encoder = ConformerEncoder()

        self.token_embedding = nn.Embedding(
            vocab_size,
            D_MODEL
        )

        decoder_layer = nn.TransformerDecoderLayer(
            d_model=D_MODEL,
            nhead=NHEAD,
            batch_first=True,
            dropout=DROPOUT
        )

        self.decoder = nn.TransformerDecoder(
            decoder_layer,
            num_layers=NUM_DECODER_LAYERS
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

        src = self.encoder(
            src
        )

        tgt = self.token_embedding(
            tgt
        )

        tgt = self.decoder_pos(
            tgt
        )

        tgt_mask = self.generate_mask(
            tgt.shape[1]
        )

        output = self.decoder(
            tgt=tgt,
            memory=src,
            tgt_mask=tgt_mask
        )

        output = self.classifier(
            output
        )

        return output 