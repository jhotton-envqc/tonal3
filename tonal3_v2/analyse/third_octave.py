from dataclasses import dataclass

import numpy as np
import pandas as pd

from acquisition.models import MeasurementSession


# ---------------------------------------------------------
# Fréquences normalisées IEC
# ---------------------------------------------------------

THIRD_OCTAVE_FREQS = [
    6.3,
    8,
    10,
    12.5,
    16,
    20,
    25,
    31.5,
    40,
    50,
    63,
    80,
    100,
    125,
    160,
    200,
    250,
    315,
    400,
    500,
    630,
    800,
    1000,
    1250,
    1600,
    2000,
    2500,
    3150,
    4000,
    5000,
    6300,
    8000,
    10000,
    12500,
    16000,
    20000,
]


@dataclass
class ThirdOctaveResult:
    spectrum: pd.DataFrame
    frequencies: np.ndarray
    fft_db: np.ndarray


class ThirdOctaveAnalyzer:

    def __init__(self, session: MeasurementSession):

        if session.signal is None:
            raise ValueError(
                "Aucun signal WAV disponible."
            )

        self.session = session

        self.signal = np.asarray(
            session.signal,
            dtype=np.float64
        )

        self.fs = session.audio.sample_rate

    # -----------------------------------------------------
    # FFT
    # -----------------------------------------------------

    def compute_fft(self):

        signal = self.signal

        signal = signal - np.mean(signal)

        n = len(signal)

        window = np.hanning(n)

        signal_windowed = signal * window

        spectrum = np.fft.rfft(signal_windowed)

        frequencies = np.fft.rfftfreq(
            n,
            d=1 / self.fs
        )

        # correction énergétique de la fenêtre
        coherent_gain = (
            np.sum(window) / len(window)
        )

        spectrum = (
            np.abs(spectrum)
            / (n * coherent_gain)
        )

        fft_db = (
            20 * np.log10(
                spectrum + 1e-30
            )
        )

        return frequencies, fft_db

    # -----------------------------------------------------
    # Limites tiers d'octave
    # -----------------------------------------------------

    @staticmethod
    def band_limits(fc):

        lower = fc / (2 ** (1 / 6))

        upper = fc * (2 ** (1 / 6))

        return lower, upper

    # -----------------------------------------------------
    # Spectre tiers d'octave
    # -----------------------------------------------------

    def compute_third_octave_spectrum(self):

        frequencies, fft_db = (
            self.compute_fft()
        )

        rows = []

        for fc in THIRD_OCTAVE_FREQS:

            lower, upper = (
                self.band_limits(fc)
            )

            mask = (
                (frequencies >= lower)
                &
                (frequencies < upper)
            )

            if not np.any(mask):

                level_db = np.nan

            else:

                band_db = fft_db[mask]

                band_energy = np.sum(
                    10 ** (band_db / 10)
                )

                level_db = (
                    10 * np.log10(
                        band_energy
                    )
                )

            # level_db += 94.0
            
            rows.append(
                {
                    "frequency": fc,
                    "level_db": level_db,
                    "f_lower": lower,
                    "f_upper": upper,
                }
            )

        spectrum = pd.DataFrame(rows)

        return ThirdOctaveResult(
            spectrum=spectrum,
            frequencies=frequencies,
            fft_db=fft_db
        )

    # -----------------------------------------------------
    # API publique
    # -----------------------------------------------------

    def analyze(self):

        result = (
            self.compute_third_octave_spectrum()
        )

        self.session.third_octave_spectrum = (
            result.spectrum.copy()
        )

        self.session.fft_frequency = (
            result.frequencies
        )

        self.session.fft_level_db = (
            result.fft_db
        )

        return result