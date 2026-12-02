from pathlib import Path

import pandas as pd

from acquisition.xlsx_reader import XlsxReader
from analyse.ni9801 import NI9801Analyzer


def print_separator(title):
    print()
    print("=" * 70)
    print(title)
    print("=" * 70)


def display_summary(summary):

    print_separator("RÉSUMÉ")

    print(
        f"LAeq : "
        f"{summary['laeq']:.2f} dBA"
    )

    print(
        f"Nombre de bandes tonales : "
        f"{summary['n_tonal_bands']}"
    )

    print(
        f"Kt maximal : "
        f"{summary['max_kt']:.1f} dB"
    )

    print(
        f"Émergence maximale : "
        f"{summary['max_emergence']:.2f} dB"
    )


def display_top_candidates(results):

    print_separator(
        "10 PLUS FORTES ÉMERGENCES"
    )

    columns = [
        "frequency",
        "level_db",
        "emergence_db",
        "threshold_db",
        "criterion_emergence",
        "criterion_level",
        "kt",
    ]

    top = (
        results[columns]
        .sort_values(
            "emergence_db",
            ascending=False
        )
        .head(10)
    )

    print(
        top.to_string(index=False)
    )


def display_detected_tones(results):

    print_separator(
        "BANDES DÉTECTÉES"
    )

    tonal = (
        results[
            results["kt"] > 0
        ]
        .sort_values(
            "frequency"
        )
    )

    if tonal.empty:

        print(
            "Aucune tonalité détectée."
        )
        return

    columns = [
        "frequency",
        "level_db",
        "level_a_db",
        "emergence_db",
        "threshold_db",
        "criterion_emergence",
        "criterion_level",
        "kt",
    ]

    print(
        tonal[columns]
        .to_string(index=False)
    )


def analyze_period(
    analyzer,
    period_index,
    label
):

    print_separator(
        f"PÉRIODE {period_index} - {label}"
    )

    summary = analyzer.summary(
        row_index=period_index
    )

    laeq, results = analyzer.analyze(
        row_index=period_index
    )

    summary = analyzer.summary(
        row_index=period_index
    )

    analyzer.session.analysis_results[
        "ni9801"
    ] = {
        "summary": summary,
        "laeq": laeq,
        "results": results,
    }

    display_summary(summary)

    display_top_candidates(results)

    display_detected_tones(results)


def main():

    xlsx_file = Path(
        r"data\130716 001.xlsx"
    )

    session = (
        XlsxReader(xlsx_file)
        .create_session()
    )

    analyzer = NI9801Analyzer(
        session
    )

    # Ligne 0
    # Mesure complète
    analyze_period(
        analyzer,
        0,
        "Mesure complète"
    )

    # Ligne 1
    # Première période
    if (
        len(
            session.total_spectra
        ) > 1
    ):
        analyze_period(
            analyzer,
            1,
            "Sous-période 1"
        )

    # Ligne 2
    # Deuxième période
    if (
        len(
            session.total_spectra
        ) > 2
    ):
        analyze_period(
            analyzer,
            2,
            "Sous-période 2"
        )


if __name__ == "__main__":
    main()