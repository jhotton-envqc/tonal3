# app.py

import streamlit as st
import numpy as np
import plotly.graph_objects as go
import matplotlib.pyplot as plt

from acquisition.xlsx_reader import XlsxReader
from analyse.ni9801 import NI9801Analyzer


st.set_page_config(
    page_title="Tonal3",
    layout="wide"
)

st.title("Tonal3")


xlsx_file = st.file_uploader(
    "Fichier XLSX",
    type=["xlsx"]
)

if xlsx_file:

    with open("temp.xlsx", "wb") as f:
        f.write(xlsx_file.getbuffer())

    reader = XlsxReader("temp.xlsx")

    session = reader.create_session()

    analyzer = NI9801Analyzer(session)
    summary = analyzer.summary()
    _, tonal_results = analyzer.analyze()


    st.subheader("Résultats NI 98-01")

    c1, c2, c3, c4, c5 = st.columns(5)

    c1.metric("LAeq", f"{summary['laeq']:.2f} dB")
    c2.metric("Bandes tonales", summary["n_tonal_bands"])
    c3.metric("Kt max", f"{summary['max_kt']:.1f} dB")
    c4.metric("Émergence max", f"{summary['max_emergence']:.2f} dB")

    freq = summary.get("max_emergence_freq")

    c5.metric(
        "Bande émergente",
        f"{freq:.0f} Hz" if freq is not None else "-"
    )

    st.subheader("Bandes tonales détectées")

    tonal_bands = tonal_results[
        tonal_results["kt"] > 0
    ].copy()

    if len(tonal_bands):

        display = tonal_bands[
            [
                "frequency",
                "level_db",
                "left_db",
                "right_db",
                "emergence_db",
                "threshold_db",
                "criterion_emergence",
                "criterion_level",
                "kt",
            ]
        ].copy()

        display.columns = [
            "Fréquence (Hz)",
            "Niveau (dB)",
            "Gauche (dB)",
            "Droite (dB)",
            "Émergence (dB)",
            "Seuil (dB)",
            "Critère émergence",
            "Critère niveau",
            "Kt (dB)",
        ]

        st.dataframe(
            display,
            use_container_width=True,
            hide_index=True,
        )



    # =========================================================
    # HISTOGRAMME TIERS D'OCTAVE NI 98-01
    # Apparence uniforme
    # =========================================================

    bands_df = analyzer.extract_spectrum()

    tonal_bands = tonal_results[
        tonal_results["kt"] > 0
    ].copy()

    tonal_freqs = set(
        tonal_bands["frequency"].astype(float)
    )

    # ---------------------------------------------------------
    # Fréquences affichées
    # ---------------------------------------------------------

    freqs = bands_df["frequency"].tolist()

    labels = [
        "12.5", "16", "20", "25", "31.5",
        "40", "50", "63", "80", "100",
        "125", "160", "200", "250",
        "315", "400", "500", "630",
        "800", "1k", "1.25k", "1.6k",
        "2k", "2.5k", "3.15k", "4k",
        "5k", "6.3k", "8k", "10k",
        "12.5k", "16k", "20k"
    ]

    # ---------------------------------------------------------
    # Identification de la tonalité
    # ---------------------------------------------------------

    tonal_title = ""

    if len(tonal_bands):

        strongest = tonal_bands.loc[
            tonal_bands["kt"].idxmax()
        ]

        tonal_title = (
            f"  |  Bande tonale détectée : "
            f"{strongest['frequency']:.0f} Hz"
        )

    # ---------------------------------------------------------
    # Axe uniforme
    # ---------------------------------------------------------

    x = np.arange(len(bands_df))

    colors = []

    for freq in freqs:

        if float(freq) in tonal_freqs:
            colors.append("#ff7f0e")  # orange
        else:
            colors.append("#4f81bd")  # bleu

    # ---------------------------------------------------------
    # Figure
    # ---------------------------------------------------------

    fig, ax = plt.subplots(
        figsize=(14, 5),
        facecolor="white"
    )

    ax.bar(
        x,
        bands_df["level_db"],
        width=0.98,
        color=colors,
        edgecolor="white",
        linewidth=0.4
    )

    # ---------------------------------------------------------
    # Axes
    # ---------------------------------------------------------

    ax.set_xlim(
        -0.5,
        len(bands_df) - 0.5
    )

    ax.set_ylim(
        0,
        bands_df["level_db"].max() + 5
    )

    ax.set_ylabel("Niveau (dB)")
    ax.set_xlabel("Fréquence centrale (Hz)")

    ax.set_xticks(x)
    ax.set_xticklabels(
        labels,
        fontsize=8
    )

    # ---------------------------------------------------------
    # Style
    # ---------------------------------------------------------

    ax.set_facecolor("white")

    ax.grid(
        axis="y",
        linestyle="-",
        linewidth=0.5,
        alpha=0.20
    )

    ax.grid(
        axis="x",
        visible=False
    )

    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)

    # ---------------------------------------------------------
    # Titre
    # ---------------------------------------------------------

    ax.set_title(
        "Spectre en tiers d'octave" + tonal_title,
        fontsize=12,
        fontweight="bold"
    )

    plt.tight_layout()

    st.pyplot(
        fig,
        clear_figure=True
    )

    # Section diagnostic #
    with st.expander("Diagnostic"):

        st.write(summary)

        st.metric(
            "Marqueurs",
            len(session.markers)
        )

        st.metric(
            "Lignes bande large",
            len(session.broadband)
        )

        st.metric(
            "Lignes spectres",
            len(session.spectra)
        )

        st.subheader("Marqueurs")

        st.dataframe(
            session.markers,
            use_container_width=True
        )

        st.subheader("Informations techniques")

        st.write(session.markers.dtypes)

        st.subheader("Feuilles")

        st.write(
            reader.get_sheet_names()
        )

        
        st.subheader("Projet")

        st.write(
            session.setup.get("Nom du Projet")
        )

        st.subheader("Instrument")

        st.write(
            session.setup.get("[Système] Référence Appareil")
        )

        st.write(
            session.setup.get("[Système] No. de série")
        )

        st.subheader("Microphone")

        st.write(
            session.setup.get("[Capteur] Nom")
        )

        st.write(
            session.setup.get("[Capteur] No. série")
        )

        st.write(
            session.setup.get("[Capteur] Sensibilité nominale")
        )

        st.write(
            session.broadband.columns[:10]
        )

        st.write(
            session.spectra.columns[:10]
        )

        st.write(
            session.broadband.iloc[0]
        )

        st.write(
            session.spectra.iloc[0]
        )