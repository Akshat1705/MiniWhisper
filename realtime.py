import torch
import librosa
import numpy as np
import sounddevice as sd
import soundfile as sf

from model import MiniWhisper
from tokenizer import Tokenizer
from config import *


# ==================================
# Beam Search Decoder
# ==================================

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

            for seq, score in beams:

                if seq[-1] == tokenizer.end_id:

                    candidates.append(
                        (seq, score)
                    )

                    continue

                decoder_input = torch.tensor(
                    [seq],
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

                for prob, idx in zip(
                    top_probs,
                    top_ids
                ):

                    candidates.append(
                        (
                            seq + [idx.item()],
                            score + prob.item()
                        )
                    )

            candidates.sort(
                key=lambda x: x[1],
                reverse=True
            )

            beams = candidates[:beam_width]

    return beams[0][0]


# ==================================
# Load Model
# ==================================

print("Loading model...")

tokenizer = Tokenizer()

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

print("Model loaded.")


# ==================================
# Audio -> Text
# ==================================

def transcribe_audio(
    audio_path
):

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

    mel = (
        mel - mel.mean()
    ) / (
        mel.std() + 1e-5
    )

    mel = mel.unsqueeze(0)

    mel = mel.to(
        DEVICE
    )

    generated_tokens = beam_search_decode(
        model,
        mel,
        tokenizer
    )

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

    return text


# ==================================
# Realtime Loop
# ==================================

duration = 3

while True:

    input(
        "\nPress ENTER to speak..."
    )

    print(
        "Recording..."
    )

    audio = sd.rec(
        int(
            duration *
            SAMPLE_RATE
        ),
        samplerate=SAMPLE_RATE,
        channels=1,
        dtype="float32"
    )

    sd.wait()

    sf.write(
        "temp.wav",
        audio,
        SAMPLE_RATE
    )

    print(
        "Transcribing..."
    )

    prediction = transcribe_audio(
        "temp.wav"
    )

    print(
        "\nPrediction:"
    )

    print(
        prediction
    )