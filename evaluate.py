import torch

from dataset import AN4Dataset

from model import MiniWhisper

from tokenizer import Tokenizer

from config import *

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

dataset = AN4Dataset(
    "an4/etc/an4_train.transcription",
    train=False
)

def predict(mel):

    generated_tokens = [
        tokenizer.start_id
    ]

    with torch.no_grad():

        for _ in range(MAX_TEXT_LENGTH):

            decoder_input = torch.tensor(
                [generated_tokens]
            ).to(DEVICE)

            outputs = model(
                mel,
                decoder_input
            )

            next_token = torch.argmax(
                outputs[0, -1]
            ).item()

            generated_tokens.append(
                next_token
            )

            if next_token == tokenizer.end_id:
                break

    tokens = generated_tokens[1:]

    if tokenizer.end_id in tokens:

        tokens = tokens[
            :tokens.index(tokenizer.end_id)
        ]

    return tokenizer.decode(tokens)

for i in range(10):

    mel, _, _ = dataset[i]

    mel = mel.unsqueeze(0)

    mel = mel.to(DEVICE)

    prediction = predict(mel)

    ground_truth = dataset.transcripts[i]

    correct = 0

    total = 10
    if prediction == ground_truth:

      correct += 1

    print(
        "\n" + "="*50
    )

    print(
        f"Sample {i+1}"
    )

    print(
        "Ground Truth:"
    )

    print(
        ground_truth
    )

    print()

    print(
        "Prediction:"
    )

    print(
        prediction
    )
    print(
    "\nAccuracy:",
    correct / total * 100
    )