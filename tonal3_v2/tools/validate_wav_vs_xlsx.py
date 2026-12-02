from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from acquisition.models import MeasurementSession
from acquisition.wav_reader import WavReader
from analyse.third_octave import ThirdOctaveAnalyzer


# ============================================================
# CONFIGURATION
# ============================================================

XLSX_PATH = Path(r"data/Project 008.xlsx")
WAV_PATH = Path(r"data/SR0.wav")

SHEET_NAME = "Enreg., Spectres"

BAND_MAPPING = {
    6.3: "LZeq 6.3Hz",
    8: "LZeq 8Hz",
    10: "LZeq 10Hz",
    12.5: "LZeq 12.5Hz",
    16: "LZeq 16Hz",
    20: "LZeq 20Hz",
    25: "LZeq 25Hz",
    31.5: "LZeq 31.5Hz",
    40: "LZeq 40Hz",
    50: "LZeq 50Hz",
    63: "LZeq 63Hz",
    80: "LZeq 80Hz",
    100: "LZeq 100Hz",
    125: "LZeq 125Hz",
    160: "LZeq 160Hz",
    200: "LZeq 200Hz",
    250: "LZeq 250Hz",
    315: "LZeq 315Hz",
    400: "LZeq 400Hz",
    500: "LZeq 500Hz",
    630: "LZeq 630Hz",
    800: "LZeq 800Hz",
    1000: "LZeq 1kHz",
    1250: "LZeq 1.25kHz",
    1600: "LZeq 1.6kHz",
    2000: "LZeq 2kHz",
    2500: "LZeq 2.5kHz",
    3150: "LZeq 3.15kHz",
    4000: "LZeq 4kHz",
    5000: "LZeq 5kHz",
    6300: "LZeq 6.3kHz",
    8000: "LZeq 8kHz",
    10000: "LZeq 10kHz",
    12500: "LZeq 12.5kHz",
    16000: "LZeq 16kHz",
    20000: "LZeq 20kHz",
}


# ============================================================
# OUTILS
# ============================================================

def energetic_average(levels_db):
    levels_db = np.asarray(levels_db, dtype=float)

    levels_db = levels_db[~np.isnan(levels_db)]

    if len(levels_db) == 0:
        return np.nan

    return 10 * np.log10(
        np.mean(
            10 ** (levels_db / 10)
        )
    )


def compute_bk_spectrum(df):

    rows = []

    for frequency, column in BAND_MAPPING.items():

        if column not in df.columns:
            print(f"Colonne absente : {column}")
            continue

        values = pd.to_numeric(
            df[column],
            errors="coerce"
        )

        leq = energetic_average(values)

        rows.append(
            {
                "frequency": frequency,
                "level_db": leq,
            }
        )

    return (
        pd.DataFrame(rows)
        .sort_values("frequency")
        .reset_index(drop=True)
    )


def compute_statistics(errors):

    errors = np.asarray(errors)

    return {
        "mean_error": np.mean(errors),
        "mae": np.mean(np.abs(errors)),
        "rmse": np.sqrt(np.mean(errors**2)),
        "max_error": np.max(np.abs(errors)),
    }


# ============================================================
# CHARGEMENT XLSX
# ============================================================

print("\n=== LECTURE XLSX ===")

xlsx_df = pd.read_excel(
    XLSX_PATH,
    sheet_name=SHEET_NAME
)

print(
    f"Nombre total de secondes : {len(xlsx_df)}"
)

xlsx_600_df = xlsx_df.head(600)

print(
    f"Nombre de secondes retenues : {len(xlsx_600_df)}"
)

if "Temps écoulé" in xlsx_600_df.columns:
    print(
        "Dernière seconde retenue :",
        xlsx_600_df["Temps écoulé"].iloc[-1]
    )

# ============================================================
# SPECTRE B&K COMPLET
# ============================================================

print("\nCalcul spectre B&K complet...")

bk_full = compute_bk_spectrum(xlsx_df)

# ============================================================
# SPECTRE B&K 600 s
# ============================================================

print("\nCalcul spectre B&K 600 s...")

bk_600 = compute_bk_spectrum(xlsx_600_df)

# ============================================================
# WAV
# ============================================================

print("\nAnalyse WAV...")

session = MeasurementSession()

WavReader(
    WAV_PATH
).populate_session(session)

analyzer = ThirdOctaveAnalyzer(session)

result = analyzer.analyze()

wav_spectrum = (
    result.spectrum[
        ["frequency", "level_db"]
    ]
    .rename(
        columns={
            "level_db": "wav_db"
        }
    )
)

# ============================================================
# COMPARAISON WAV / B&K 600 s
# ============================================================

comparison = pd.merge(
    bk_600.rename(
        columns={
            "level_db": "bk_600_db"
        }
    ),
    wav_spectrum,
    on="frequency",
)

comparison["error_db"] = (
    comparison["wav_db"]
    - comparison["bk_600_db"]
)

stats = compute_statistics(
    comparison["error_db"]
)

print("\n")
print("=" * 70)
print("B&K 600 s vs WAV 600 s")
print("=" * 70)

print(comparison)

print("\nSTATISTIQUES")

print(
    f"Erreur moyenne      : {stats['mean_error']:.2f} dB"
)

print(
    f"Erreur absolue moy. : {stats['mae']:.2f} dB"
)

print(
    f"RMSE                : {stats['rmse']:.2f} dB"
)

print(
    f"Erreur max          : {stats['max_error']:.2f} dB"
)

# ============================================================
# COMPARAISON B&K COMPLET / B&K 600 s
# ============================================================

bk_window = pd.merge(
    bk_full.rename(
        columns={
            "level_db": "full_db"
        }
    ),
    bk_600.rename(
        columns={
            "level_db": "first600_db"
        }
    ),
    on="frequency",
)

bk_window["difference_db"] = (
    bk_window["first600_db"]
    - bk_window["full_db"]
)

print("\n")
print("=" * 70)
print("B&K COMPLET vs B&K 600 s")
print("=" * 70)

print(bk_window)

# ============================================================
# EXPORT CSV
# ============================================================

comparison.to_csv(
    "comparison_wav_vs_bk600.csv",
    index=False,
)

bk_window.to_csv(
    "comparison_bk_full_vs_600s.csv",
    index=False,
)

# ============================================================
# FIGURE 1
# ============================================================

plt.figure(figsize=(12, 6))

plt.semilogx(
    comparison["frequency"],
    comparison["bk_600_db"],
    marker="o",
    label="B&K 600 s"
)

plt.semilogx(
    comparison["frequency"],
    comparison["wav_db"],
    marker="s",
    label="WAV tonal3"
)

plt.grid(True, which="both")
plt.xlabel("Fréquence (Hz)")
plt.ylabel("Niveau (dB)")
plt.title("Validation WAV 600 s vs B&K 600 s")
plt.legend()
plt.tight_layout()

plt.savefig(
    "wav_vs_bk600.png",
    dpi=300
)

# ============================================================
# FIGURE 2
# ============================================================

plt.figure(figsize=(12, 6))

plt.semilogx(
    bk_window["frequency"],
    bk_window["full_db"],
    marker="o",
    label="Mesure complète"
)

plt.semilogx(
    bk_window["frequency"],
    bk_window["first600_db"],
    marker="s",
    label="600 premières secondes"
)

plt.grid(True, which="both")
plt.xlabel("Fréquence (Hz)")
plt.ylabel("Niveau (dB)")
plt.title("Influence de la période d'analyse")
plt.legend()
plt.tight_layout()

plt.savefig(
    "bk_full_vs_600s.png",
    dpi=300
)

plt.show()

print("\nFichiers générés :")
print(" - comparison_wav_vs_bk600.csv")
print(" - comparison_bk_full_vs_600s.csv")
print(" - wav_vs_bk600.png")
print(" - bk_full_vs_600s.png")