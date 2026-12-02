from pathlib import Path

import numpy as np
from scipy.io import wavfile


def main():

    wav_file = Path(
        r"data\SR0.wav"
    )

    sample_rate, signal = wavfile.read(
        wav_file
    )

    print("\n=== FORMAT ===\n")

    print(
        f"Sample rate : {sample_rate}"
    )

    print(
        f"Dtype : {signal.dtype}"
    )

    print(
        f"Shape : {signal.shape}"
    )

    print("\n=== SIGNAL BRUT ===\n")

    print(
        f"Min : {signal.min()}"
    )

    print(
        f"Max : {signal.max()}"
    )

    print(
        f"Valeur absolue max : "
        f"{np.max(np.abs(signal))}"
    )

    print()

    print(
        "Percentile 99,9% :",
        np.percentile(
            np.abs(signal),
            99.9
        )
    )

    print(
        "Percentile 99,99% :",
        np.percentile(
            np.abs(signal),
            99.99
        )
    )

    print(
        "Percentile 99,999% :",
        np.percentile(
            np.abs(signal),
            99.999
        )
    )

    print("\n=== RMS BRUT ===\n")

    rms = np.sqrt(
        np.mean(
            signal.astype(
                np.float64
            ) ** 2
        )
    )

    print(
        f"RMS : {rms}"
    )

    print("\n=== PREMIERS ÉCHANTILLONS ===\n")

    print(signal[:20])

    print("\n=== RMS PAR SECONDE ===\n")

    window = sample_rate

    for i in range(10):

        start = i * window
        stop = start + window

        chunk = signal[start:stop]

        rms = np.sqrt(
            np.mean(
                chunk.astype(np.float64) ** 2
            )
        )

        print(
            f"{i:02d} s : {rms:.3f}"
        ) 


if __name__ == "__main__":
    main()