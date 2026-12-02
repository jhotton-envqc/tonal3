# tools/validate_third_octave.py

from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from acquisition.xlsx_reader import XlsxReader
from acquisition.wav_reader import WavReader
from analyse.third_octave import (
    ThirdOctaveAnalyzer
)


# ==========================================================
# Chargement du projet
# ==========================================================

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


# ==========================================================
# Spectre B&K (référence)
# ==========================================================

def extract_bk_spectrum(session):

    lzeq_cols = [
        col
        for col in session.spectra.columns
        if str(col).startswith("LZeq ")
    ]

    spectra = (
        session.spectra[lzeq_cols]
        .apply(
            pd.to_numeric,
            errors="coerce"
        )
    )

    mean_levels = spectra.mean()

    rows = []

    for column, level in mean_levels.items():

        freq_text = (
            column
            .replace("LZeq ", "")
            .replace("Hz", "")
        )

        if "k" in freq_text:
            freq = (
                float(
                    freq_text.replace("k", "")
                )
                * 1000
            )
        else:
            freq = float(freq_text)

        rows.append(
            {
                "frequency": freq,
                "bk_db": float(level)
            }
        )

    bk_df = (
        pd.DataFrame(rows)
        .sort_values("frequency")
        .reset_index(drop=True)
    )

    return bk_df


# ==========================================================
# Spectre tonal3
# ==========================================================

def extract_tonal3_spectrum(session):

    print(session.calibration)

    analyzer = ThirdOctaveAnalyzer(
        session
    )

    result = analyzer.analyze()

    return result.spectrum[
        ["frequency", "level_db"]
    ].rename(
        columns={
            "level_db": "tonal3_db"
        }
    )


# ==========================================================
# Comparaison
# ==========================================================

def compare_spectra(
    bk_df,
    tonal3_df
):

    rows = []

    for _, bk_row in bk_df.iterrows():

        freq = bk_row["frequency"]

        match = tonal3_df[
            np.isclose(
                tonal3_df["frequency"],
                freq,
                atol=1.0
            )
        ]

        if match.empty:
            continue

        tonal3_level = (
            match.iloc[0]["tonal3_db"]
        )

        error = (
            tonal3_level
            - bk_row["bk_db"]
        )

        rows.append(
            {
                "frequency": freq,
                "bk_db": bk_row["bk_db"],
                "tonal3_db": tonal3_level,
                "error_db": error
            }
        )

    comparison = pd.DataFrame(rows)

    return comparison


# ==========================================================
# Statistiques
# ==========================================================

def print_statistics(comparison):

    errors = comparison["error_db"]

    mean_error = errors.mean()

    mean_abs_error = (
        np.abs(errors)
        .mean()
    )

    rmse = np.sqrt(
        np.mean(
            errors ** 2
        )
    )

    max_error = (
        np.abs(errors)
        .max()
    )

    print()
    print("=" * 70)
    print("STATISTIQUES DE VALIDATION")
    print("=" * 70)

    print(
        f"Erreur moyenne      : "
        f"{mean_error:.2f} dB"
    )

    print(
        f"Erreur absolue moy. : "
        f"{mean_abs_error:.2f} dB"
    )

    print(
        f"RMSE                : "
        f"{rmse:.2f} dB"
    )

    print(
        f"Erreur max          : "
        f"{max_error:.2f} dB"
    )

    print()


# ==========================================================
# Graphique
# ==========================================================

def plot_validation(comparison):

    plt.figure(
        figsize=(12, 5)
    )

    plt.plot(
        comparison["frequency"],
        comparison["bk_db"],
        marker="o",
        label="B&K"
    )

    plt.plot(
        comparison["frequency"],
        comparison["tonal3_db"],
        marker="s",
        label="tonal3"
    )

    plt.xscale("log")

    plt.xlabel(
        "Fréquence (Hz)"
    )

    plt.ylabel(
        "Niveau (dB)"
    )

    plt.title(
        "Validation tiers d'octave"
    )

    plt.grid(
        True,
        which="both",
        alpha=0.3
    )

    plt.legend()

    plt.tight_layout()

    plt.show()


# ==========================================================
# Main
# ==========================================================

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

    print()
    print("=" * 70)
    print("SPECTRE B&K")
    print("=" * 70)

    bk_df = extract_bk_spectrum(
        session
    )

    print(
        bk_df.round(2)
    )

    print()
    print("=" * 70)
    print("SPECTRE TONAL3")
    print("=" * 70)

    tonal3_df = (
        extract_tonal3_spectrum(
            session
        )
    )

    print(
        tonal3_df.round(2)
    )

    comparison = compare_spectra(
        bk_df,
        tonal3_df
    )

    print()
    print("=" * 70)
    print("COMPARAISON")
    print("=" * 70)

    print(
        comparison.round(2)
    )

    print_statistics(
        comparison
    )

    comparison.to_csv(
        "validation_third_octave.csv",
        index=False
    )

    print(
        "\nFichier enregistré : validation_third_octave.csv"
    )


    plot_validation(
        comparison
    )


if __name__ == "__main__":
    main()