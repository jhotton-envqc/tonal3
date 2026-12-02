from pathlib import Path
from scipy.io import wavfile
import numpy as np

wav_path = Path(r"data/SR0_G.wav")

sample_rate, signal = wavfile.read(wav_path)

print("\n=== WAV ===\n")

print("Sample rate :", sample_rate)
print("Shape       :", signal.shape)
print("dtype       :", signal.dtype)

print("\n=== STATISTIQUES ===\n")

print("Min         :", signal.min())
print("Max         :", signal.max())

print(
    "Abs max     :",
    np.max(np.abs(signal))
)

print(
    "Mean        :",
    np.mean(signal)
)

rms = np.sqrt(
    np.mean(
        signal.astype(np.float64) ** 2
    )
)

print(
    "RMS brut    :",
    rms
)

print(
    "20log10(RMS):",
    20 * np.log10(rms)
)