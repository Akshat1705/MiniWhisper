SAMPLE_RATE = 16000

N_MELS = 80

BATCH_SIZE = 4

LEARNING_RATE = 1e-4

EPOCHS = 20

D_MODEL = 128

NHEAD = 4

NUM_ENCODER_LAYERS = 2

NUM_DECODER_LAYERS = 2

MAX_TEXT_LENGTH = 200

import torch

DEVICE = (
    "cuda"
    if torch.cuda.is_available()
    else "cpu"
)