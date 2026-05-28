import os
import wave
import numpy as np

RAW_DIR = "an4/wav/an4_clstk"

OUTPUT_DIR = "an4/wav_converted"

os.makedirs(OUTPUT_DIR, exist_ok=True)

for root, dirs, files in os.walk(RAW_DIR):

    for file in files:

        if file.endswith(".raw"):

            raw_path = os.path.join(root, file)

            with open(raw_path, "rb") as f:
                raw_data = f.read()

            audio = np.frombuffer(
                raw_data,
                dtype=np.int16
            )

            wav_path = os.path.join(
                OUTPUT_DIR,
                file.replace(".raw", ".wav")
            )

            with wave.open(wav_path, "w") as wf:

                wf.setnchannels(1)

                wf.setsampwidth(2)

                wf.setframerate(16000)

                wf.writeframes(audio.tobytes())

print("Conversion complete")