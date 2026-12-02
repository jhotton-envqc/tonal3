from pathlib import Path

import numpy as np
from scipy.io import wavfile

from acquisition.models import AudioInfo


class WavReader:
    def __init__(self, path):
        self.path = Path(path)

    # ------------------------------------------------------------
    # Lecture du WAV
    # ------------------------------------------------------------

    def read(self):
        sample_rate, signal = wavfile.read(self.path)

        return sample_rate, signal

    # ------------------------------------------------------------
    # Détection du bit depth
    # ------------------------------------------------------------

    @staticmethod
    def detect_bit_depth(signal):
        dtype = signal.dtype

        if dtype == np.int16:
            return 16

        if dtype == np.int32:
            # Plusieurs B&K exportent du 24 bits dans un
            # conteneur int32.
            return 24

        if dtype == np.float32:
            return 32

        if dtype == np.float64:
            return 64

        return None

    # ------------------------------------------------------------
    # Normalisation
    # ------------------------------------------------------------

    @staticmethod
    def normalize(signal):

        if signal.dtype == np.int16:
            return signal.astype(np.float64) / 32768.0

        if signal.dtype == np.int32:

            # Hypothèse B&K :
            # 24 bits PCM signé dans conteneur int32

            return (
                signal.astype(np.float64)
                / (2 ** 23)
            )

        if np.issubdtype(signal.dtype, np.floating):
            return signal.astype(np.float64)

        return signal.astype(np.float64)

    # ------------------------------------------------------------
    # Informations audio
    # ------------------------------------------------------------

    def extract_audio_info(self, sample_rate, signal):
        if signal.ndim == 1:
            channels = 1
            n_samples = len(signal)

        else:
            channels = signal.shape[1]
            n_samples = signal.shape[0]

        duration_seconds = n_samples / sample_rate

        return AudioInfo(
            sample_rate=sample_rate,
            channels=channels,
            duration_seconds=duration_seconds,
            bit_depth=self.detect_bit_depth(signal)
        )

    # ------------------------------------------------------------
    # Session
    # ------------------------------------------------------------

    def populate_session(self, session):
        sample_rate, raw_signal = self.read()


        print("\n=== RAW SIGNAL ===")
        print("dtype :", raw_signal.dtype)
        print("min   :", raw_signal.min())
        print("max   :", raw_signal.max())
        print(
            "abs max :",
            np.max(np.abs(raw_signal))
        )

        audio_info = self.extract_audio_info(
            sample_rate,
            raw_signal
        )

        normalized_signal = self.normalize(
            raw_signal
        )

        session.wav_path = self.path
        session.signal = normalized_signal

        if session.audio is None:
            session.audio = audio_info

        else:
            session.audio.sample_rate = (
                audio_info.sample_rate
            )

            session.audio.channels = (
                audio_info.channels
            )

            session.audio.duration_seconds = (
                audio_info.duration_seconds
            )

            if session.audio.bit_depth is None:
                session.audio.bit_depth = (
                    audio_info.bit_depth
                )

        print("\n=== AUDIO INFO ===")

        print(
            "bit depth :",
            session.audio.bit_depth
        )

        print(
            "sample rate :",
            session.audio.sample_rate
        )

        print(
            "duration :",
            session.audio.duration_seconds
        )

        # --------------------------------------------------------
        # Mise à jour de la validité
        # --------------------------------------------------------

        session.validity.has_wav = True

        if (
            session.validity.has_calibration
            and session.validity.has_z_weighted_signal
        ):
            session.validity.iso2007_available = True
            session.validity.iso2017_available = True

        return session