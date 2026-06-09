import torch
import librosa
import numpy as np

from jiwer import wer

from model import MiniWhisper
from tokenizer import Tokenizer
from dataset import AN4Dataset
from config import *


# ------------------------
# Beam Search
# ------------------------

def beam_search_decode(
    model,
    mel,
    tokenizer,
    beam_width=3
):

    beams = [([tokenizer.start_id], 0.0)]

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

                for p, idx in zip(
                    top_probs,
                    top_ids
                ):

                    candidates.append(
                        (
                            seq + [idx.item()],
                            score + p.item()
                        )
                    )

            candidates.sort(
                key=lambda x: x[1],
                reverse=True
            )

            beams = candidates[:beam_width]

    return beams[0][0]


# ------------------------
# Load Model
# ------------------------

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

# ------------------------
# Load Dataset
# ------------------------

dataset = AN4Dataset(
    "an4/etc/an4_train.transcription"
)

NUM_SAMPLES = 50

total_wer = 0
correct = 0

print("\nEvaluating...\n")

for i in range(NUM_SAMPLES):

    audio_path = dataset.audio_paths[i]

    ground_truth = dataset.transcripts[i]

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

    mel = mel.to(DEVICE)

    generated_tokens = beam_search_decode(
        model,
        mel,
        tokenizer,
        beam_width=3
    )

    tokens = generated_tokens[1:]

    if tokenizer.end_id in tokens:

        tokens = tokens[
            :tokens.index(
                tokenizer.end_id
            )
        ]

    prediction = tokenizer.decode(
        tokens
    )

    sample_wer = wer(
        ground_truth,
        prediction
    )

    total_wer += sample_wer

    if prediction == ground_truth:

        correct += 1

    print("=" * 50)

    print(f"Sample {i+1}")

    print("GT :", ground_truth)

    print("PR :", prediction)

    print(
        f"WER: {sample_wer:.3f}"
    )

avg_wer = total_wer / NUM_SAMPLES

accuracy = (
    correct / NUM_SAMPLES
) * 100

print("\n")
print("=" * 60)

print(
    f"Average WER: {avg_wer:.4f}"
)

print(
    f"Exact Match Accuracy: {accuracy:.2f}%"
)

print("=" * 60)