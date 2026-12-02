from pathlib import Path

import numpy as np
import pandas as pd

from acquisition.xlsx_reader import XlsxReader
from acquisition.wav_reader import WavReader
from acquisition.calibration import SignalCalibrator


# ------------------------------------------------------------
# Recherche automatique d'une colonne de niveau
# ------------------------------------------------------------

CANDIDATE_COLUMNS = [
    "LZeq",
    "LZeq [dB]",
    "LZeq dB",
]


def find_reference_level(df: pd.DataFrame):
    """
    Recherche une colonne de niveau utilisable.
    """

    for column in df.columns:
        column_str = str(column).strip()

        if column_str in CANDIDATE_COLUMNS:

            series = pd.to_numeric(
                df[column],
                errors="coerce"
            )

            series = series.dropna()

            if len(series) > 0:
                return column_str, float(series.mean())

    return None, None


# ------------------------------------------------------------
# Chargement du projet
# ------------------------------------------------------------

def load_session(xlsx_file, wav_file):

    session = (
        XlsxReader(xlsx_file)
        .create_session()
    )

    session = (
        WavReader(wav_file)
        .populate_session(session)
    )

    return session


# ------------------------------------------------------------
# Comparaison
# ------------------------------------------------------------

def compare_levels(session):

    broadband = session.broadband

    if broadband.empty:
        print(
            "Erreur : feuille "
            "'Enreg., Bde large' vide."
        )
        return

    column_name, bk_level = (
        find_reference_level(
            broadband
        )
    )

    if bk_level is None:

        print()
        print(
            "Impossible de trouver "
            "une colonne LZeq / LAeq / LCeq."
        )

        print()
        print("Colonnes disponibles :")

        for c in broadband.columns:
            print(f"  - {c}")

        return

    # =========================
    # AJOUTER CE BLOC
    # =========================

    print("\n=== STATISTIQUES LAeq ===")
    print(broadband["LAeq"].describe())

    print(
        "\nLAeq maximum :",
        broadband["LAeq"].max()
    )

    print(
        "LAeq minimum :",
        broadband["LAeq"].min()
    )

    print("\n=== STATISTIQUES LCeq ===")
    print(broadband["LCeq"].describe())

    print(
        "\nLCeq maximum :",
        broadband["LCeq"].max()
    )

    print(
        "LCeq minimum :",
        broadband["LCeq"].min()
    )

    print(
        "\nLAFmax maximum :",
        broadband["LAFmax"].max()
    )

    # =========================
    # FIN DU BLOC
    # =========================

    print("\n=== CALIBRATION ===")
    print(session.calibration)

    signal = session.signal

    rms = np.sqrt(
        np.mean(
            signal.astype(np.float64) ** 2
        )
    )

    tonal3_level = (
        20 * np.log10(rms)
    )

    print("\n=== RMS ===")
    print("RMS :", rms)

    print(
        "20log10(RMS) :",
        tonal3_level
    )

    peak = np.max(np.abs(signal))

    print("\n=== FULL SCALE ===")
    print("Peak :", peak)

    print(
        "Sensibilité (mV/Pa) :",
        session.calibration.calibration_sensitivity_mv_pa
    )

    difference = (
        tonal3_level - bk_level
    )

    print()
    print("=" * 70)
    print("COMPARAISON DES NIVEAUX")
    print("=" * 70)

    print()

    print(
        f"Colonne utilisée : "
        f"{column_name}"
    )

    print(
        f"Niveau B&K      : "
        f"{bk_level:.2f} dB"
    )

    print(
        f"Niveau Tonal3   : "
        f"{tonal3_level:.2f} dB"
    )

    print(
        f"Écart           : "
        f"{difference:+.2f} dB"
    )

    print()

    if abs(difference) < 0.5:
        print(
            "✅ Calibration probablement valide "
            "(écart < 0,5 dB)"
        )

    elif abs(difference) < 1.0:
        print(
            "⚠ Calibration plausible "
            "(écart < 1 dB)"
        )

    else:
        print(
            "❌ Calibration à vérifier"
        )


# ------------------------------------------------------------
# Main
# ------------------------------------------------------------

def main():

    xlsx_file = Path(
        r"data/Project 008.xlsx"
    )

    wav_file = Path(
        r"data/SR0.wav"
    )

    session = load_session(
        xlsx_file,
        wav_file
    )

    # ==========================
    # DIAGNOSTIC TEMPORAIRE
    # ==========================

    print("\nCOLONNES DISPONIBLES\n")

    for col in session.broadband.columns:
        print(col)

    print("\nPREMIÈRES LIGNES\n")
    print(session.broadband.head())

    print("\n=== SPECTRA COLUMNS ===\n")

    for col in session.spectra.columns:
        print(col)

    print("\n=== SPECTRA HEAD ===\n")
    print(session.spectra.head())

    # ==========================================================
    # Reconstruction du LZeq global à partir des bandes
    # ==========================================================

    lzeq_cols = [
        c
        for c in session.spectra.columns
        if str(c).startswith("LZeq ")
    ]

    print("\n=== LZEQ BANDS ===")
    print("Nombre de bandes :", len(lzeq_cols))

    spectra_db = session.spectra[lzeq_cols]

    linear_energy = (
        10 ** (spectra_db / 10.0)
    ).sum(axis=1)

    lzeq_global = (
        10 * np.log10(linear_energy)
    )

    print("\n=== LZEQ RECONSTRUIT ===")
    print(lzeq_global.describe())

    print(
        "\nLZeq moyen reconstruit :",
        lzeq_global.mean()
    )

    # RMS du signal WAV
    signal = session.signal

    rms = np.sqrt(
        np.mean(
            signal.astype(np.float64) ** 2
        )
    )

    dbfs = 20 * np.log10(rms)

    print("\n=== DBFS WAV ===")
    print("RMS :", rms)
    print("dBFS :", dbfs)

    offset = (
        lzeq_global.mean()
        - dbfs
    )

    print("\n=== OFFSET ===")
    print("Offset LZeq - dBFS :", offset)


    # ==========================

    compare_levels(
        session
    )


if __name__ == "__main__":
    main()