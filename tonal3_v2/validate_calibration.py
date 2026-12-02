from pathlib import Path

import numpy as np

from acquisition.xlsx_reader import XlsxReader
from acquisition.wav_reader import WavReader
from acquisition.calibration import SignalCalibrator


def print_header(title):
    print()
    print("=" * 70)
    print(title)
    print("=" * 70)


def display_metadata(session):
    print_header("SESSION")

    if session.instrument:
        print(
            f"Projet : "
            f"{session.instrument.project_name}"
        )

        print(
            f"Instrument : "
            f"{session.instrument.instrument_type}"
        )

        print(
            f"Microphone : "
            f"{session.instrument.microphone_type}"
        )

    if session.audio:
        print(
            f"Echantillonnage : "
            f"{session.audio.sample_rate} Hz"
        )

        print(
            f"Canaux : "
            f"{session.audio.channels}"
        )

        print(
            f"Durée : "
            f"{session.audio.duration_seconds:.1f} s"
        )

        print(
            f"Résolution : "
            f"{session.audio.bit_depth} bits"
        )

        print(
            f"Gain automatique : "
            f"{session.audio.auto_gain}"
        )

        print(
            f"Pondération : "
            f"{session.audio.weighting}"
        )

    if session.calibration:
        print(
            f"Sensibilité calibrée : "
            f"{session.calibration.calibration_sensitivity_mv_pa:.3f} "
            f"mV/Pa"
        )


def display_validity(session):
    print_header("VALIDITÉ")

    validity = session.validity

    print(
        f"NI 98-01 disponible : "
        f"{validity.ni9801_available}"
    )

    print(
        f"ISO 2007 disponible : "
        f"{validity.iso2007_available}"
    )

    print(
        f"ISO 2017 disponible : "
        f"{validity.iso2017_available}"
    )

    print(
        f"Calibration disponible : "
        f"{validity.has_calibration}"
    )

    print(
        f"Signal Z disponible : "
        f"{validity.has_z_weighted_signal}"
    )


def display_signal_statistics(signal):
    print_header("STATISTIQUES DU SIGNAL")

    print(f"Nb échantillons : {len(signal):,}")

    print(
        f"Min : {np.min(signal):.6f}"
    )

    print(
        f"Max : {np.max(signal):.6f}"
    )

    print(
        f"Moyenne : {np.mean(signal):.6f}"
    )

    print(
        f"RMS : "
        f"{np.sqrt(np.mean(signal**2)):.6f}"
    )


def validate_calibration(session):
    print_header("CALIBRATION")

    calibrator = SignalCalibrator(session)

    pressure = calibrator.signal_to_pressure()

    overall_spl = calibrator.overall_spl()

    pressure_rms = np.sqrt(
        np.mean(pressure**2)
    )

    print(
        f"Pression RMS : "
        f"{pressure_rms:.6f} Pa"
    )

    print(
        f"Niveau global calculé : "
        f"{overall_spl:.2f} dB SPL"
    )

    print()

    print("Résumé calibration :")

    for key, value in (
        calibrator.summary().items()
    ):
        print(f"  {key}: {value}")

    return overall_spl


def main():
    # --------------------------------------------------
    # À adapter selon chaque projet
    # --------------------------------------------------

    xlsx_file = Path(
        r"data/Project 008.xlsx"
    )

    wav_file = Path(
        r"data/SR0.wav"
    )

    # --------------------------------------------------
    # Chargement XLSX
    # --------------------------------------------------

    xlsx_reader = XlsxReader(
        xlsx_file
    )

    session = (
        xlsx_reader.create_session()
    )

    # --------------------------------------------------
    # Chargement WAV
    # --------------------------------------------------

    wav_reader = WavReader(
        wav_file
    )

    session = (
        wav_reader.populate_session(
            session
        )
    )

    # --------------------------------------------------
    # Validation
    # --------------------------------------------------

    display_metadata(session)

    display_validity(session)

    display_signal_statistics(
        session.signal
    )

    validate_calibration(
        session
    )

    print()
    print(
        "Validation terminée."
    )


if __name__ == "__main__":
    main()