import torch
import librosa
import numpy as np

from model import MiniWhisper
from tokenizer import Tokenizer
from config import *


# ----------------------------
# Beam Search Decoder
# ----------------------------

def beam_search_decode(
    model,
    mel,
    tokenizer,
    beam_width=3
):

    beams = [
        (
            [tokenizer.start_id],
            0.0
        )
    ]

    with torch.no_grad():

        for _ in range(MAX_TEXT_LENGTH):

            candidates = []

            for sequence, score in beams:

                # Stop expanding completed sequences
                if sequence[-1] == tokenizer.end_id:

                    candidates.append(
                        (
                            sequence,
                            score
                        )
                    )

                    continue

                decoder_input = torch.tensor(
                    [sequence],
                    device=DEVICE
                )

                outputs = model(
                    mel,
                    decoder_input
                )

                log_probs = torch.log_softmax(
                    outputs[0, -1],
                    dim=-1
                )

                top_probs, top_ids = torch.topk(
                    log_probs,
                    beam_width
                )

                for prob, token_id in zip(
                    top_probs,
                    top_ids
                ):

                    new_sequence = (
                        sequence
                        + [token_id.item()]
                    )

                    new_score = (
                        score
                        + prob.item()
                    )

                    candidates.append(
                        (
                            new_sequence,
                            new_score
                        )
                    )

            candidates = sorted(
                candidates,
                key=lambda x: x[1],
                reverse=True
            )

            beams = candidates[:beam_width]

            # Stop if all beams ended
            all_finished = True

            for seq, _ in beams:

                if seq[-1] != tokenizer.end_id:

                    all_finished = False
                    break

            if all_finished:
                break

    best_sequence = beams[0][0]

    return best_sequence


# ----------------------------
# Load Tokenizer
# ----------------------------

tokenizer = Tokenizer()

# ----------------------------
# Load Model
# ----------------------------

model = MiniWhisper().to(
    DEVICE
)

checkpoint = torch.load(
    "mini_whisper_best.pth",
    map_location=DEVICE
)

model.load_state_dict(
    checkpoint["model_state_dict"]
)

model.eval()

# ----------------------------
# Load Audio
# ----------------------------

audio_path = "test.wav"

audio, sr = librosa.load(
    audio_path,
    sr=SAMPLE_RATE
)

# ----------------------------
# Mel Spectrogram
# ----------------------------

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

# Same normalization as training

mel = (
    mel - mel.mean()
) / (
    mel.std() + 1e-5
)

mel = mel.unsqueeze(0)

mel = mel.to(DEVICE)

# ----------------------------
# Decode
# ----------------------------

generated_tokens = beam_search_decode(
    model=model,
    mel=mel,
    tokenizer=tokenizer,
    beam_width=3
)

# ----------------------------
# Convert Tokens To Text
# ----------------------------

tokens = generated_tokens[1:]

if tokenizer.end_id in tokens:

    tokens = tokens[
        :tokens.index(
            tokenizer.end_id
        )
    ]

text = tokenizer.decode(
    tokens
)

# ----------------------------
# Output
# ----------------------------

print("\nGenerated Tokens:")
print(generated_tokens)

print("\nPrediction:")
print(text)