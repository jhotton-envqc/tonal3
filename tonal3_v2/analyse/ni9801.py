from dataclasses import dataclass

import numpy as np
import pandas as pd

from acquisition.models import MeasurementSession


@dataclass
class NI9801BandResult:
    frequency: float
    
    level_db: float
    level_a_db: float

    left_db: float
    right_db: float

    emergence_db: float

    threshold_db: float

    criterion_emergence: bool
    criterion_level: bool

    kt: float


class NI9801Analyzer:

    A_WEIGHTING = {
        16: -56.7,
        20: -50.5,
        25: -44.7,
        31.5: -39.4,
        40: -34.6,
        50: -30.2,
        63: -26.2,
        80: -22.5,
        100: -19.1,
        125: -16.1,
        160: -13.4,
        200: -10.9,
        250: -8.6,
        315: -6.6,
        400: -4.8,
        500: -3.2,
        630: -1.9,
        800: -0.8,
        1000: 0.0,
        1250: 0.6,
        1600: 1.0,
        2000: 1.2,
        2500: 1.3,
        3150: 1.2,
        4000: 1.0,
        5000: 0.5,
        6300: -0.1,
        8000: -1.1,
        10000: -2.5,
        12500: -4.3,
        16000: -6.6,
        20000: -9.3,
    }

    def __init__(self, session: MeasurementSession):
        self.session = session

    # ---------------------------------------------------------
    # Seuil NI 98-01
    # ---------------------------------------------------------

    @staticmethod
    def emergence_threshold(frequency):

        if frequency <= 125:
            return 15.0

        if frequency <= 400:
            return 8.0

        return 5.0

    @classmethod
    def a_weighting(cls, frequency):

        return cls.A_WEIGHTING.get(
            frequency,
            0.0
        )


    # ---------------------------------------------------------
    # Extraction colonnes LZeq
    # ---------------------------------------------------------

    def get_spectrum_columns(self):

        columns = []

        for col in self.session.total_spectra.columns:

            if not str(col).startswith("LZeq "):
                continue

            columns.append(col)

        return columns

    # ---------------------------------------------------------
    # Conversion libellé -> fréquence
    # ---------------------------------------------------------

    @staticmethod
    def parse_frequency(column_name):

        freq = (
            column_name
            .replace("LZeq ", "")
            .replace("Hz", "")
            .replace("kHz", "k")
        )

        if "k" in freq:
            value = float(
                freq.replace("k", "")
            )
            return value * 1000.0

        return float(freq)

    # ---------------------------------------------------------
    # Sélection de période
    # ---------------------------------------------------------

    def get_period(
        self,
        row_index=0
    ):
        """
        row_index=0
        période complète

        row_index=1
        première sous-période

        row_index=2
        seconde sous-période
        """

        spectrum_row = (
            self.session.total_spectra
            .iloc[row_index]
        )

        broadband_row = (
            self.session.total_broadband
            .iloc[row_index]
        )

        return (
            spectrum_row,
            broadband_row
        )

    # ---------------------------------------------------------
    # Construction du spectre
    # ---------------------------------------------------------

    def extract_spectrum(
        self,
        row_index=0
    ):

        spectrum_row, _ = (
            self.get_period(row_index)
        )

        frequencies = []
        levels = []

        for col in self.get_spectrum_columns():

            frequencies.append(
                self.parse_frequency(col)
            )

            levels.append(
                float(spectrum_row[col])
            )

        return pd.DataFrame(
            {
                "frequency": frequencies,
                "level_db": levels,
            }
        )

    # ---------------------------------------------------------
    # Analyse NI 98-01
    # ---------------------------------------------------------

    def analyze(
        self,
        row_index=0
    ):

        spectrum_row, broadband_row = (
            self.get_period(row_index)
        )

        laeq = float(
            broadband_row["LAeq"]
        )

        spectrum = self.extract_spectrum(
            row_index
        )

        results = []

        for i in range(
            1,
            len(spectrum) - 1
        ):

            frequency = (
                spectrum.iloc[i]["frequency"]
            )

            center = (
                spectrum.iloc[i]["level_db"]
            )

            level_a = (
                center
                + self.a_weighting(
                    frequency
                )
            )

            left = (
                spectrum.iloc[i - 1]["level_db"]
            )

            right = (
                spectrum.iloc[i + 1]["level_db"]
            )

            adjacent = max(
                left,
                right
            )

            emergence = (
                center - adjacent
            )

            threshold = (
                self.emergence_threshold(
                    frequency
                )
            )

            criterion_emergence = (
                emergence >= threshold
            )

            criterion_level = (
                level_a >= (
                    laeq - 15.0
                )
            )

            kt = (
                5.0
                if (
                    criterion_emergence
                    and criterion_level
                )
                else 0.0
            )

            results.append(
                NI9801BandResult(
                    frequency=frequency,

                    level_db=center,
                    level_a_db=level_a,

                    left_db=left,
                    right_db=right,

                    emergence_db=emergence,

                    threshold_db=threshold,

                    criterion_emergence=(
                        criterion_emergence
                    ),

                    criterion_level=(
                        criterion_level
                    ),

                    kt=kt,
                )
            )

        return (
            laeq,
            pd.DataFrame(
                [
                    vars(r)
                    for r in results
                ]
            )
        )

    # ---------------------------------------------------------
    # Résumé
    # ---------------------------------------------------------
    def summary(
        self,
        row_index=0
    ):
        laeq, results = self.analyze(
            row_index
        )

        tonal = results[
            results["kt"] > 0
        ]

        if len(results):
            idx_max_emergence = (
                results["emergence_db"]
                .idxmax()
            )

            max_emergence = float(
                results.loc[
                    idx_max_emergence,
                    "emergence_db"
                ]
            )

            max_emergence_freq = float(
                results.loc[
                    idx_max_emergence,
                    "frequency"
                ]
            )
        else:
            max_emergence = 0.0
            max_emergence_freq = None

        return {
            "laeq": laeq,
            "n_tonal_bands": len(
                tonal
            ),
            "max_kt": (
                tonal["kt"].max()
                if len(tonal)
                else 0.0
            ),
            "max_emergence": max_emergence,
            "max_emergence_freq": max_emergence_freq,
        }

        def store_results(
            self,
            row_index=0
        ):

            laeq, results = self.analyze(
                row_index=row_index
            )

            summary = self.summary(
                row_index=row_index
            )

            self.session.analysis_results[
                "ni9801"
            ] = {
                "summary": summary,
                "laeq": laeq,
                "results": results,
            }

            return (
                laeq,
                results,
                summary,
            )