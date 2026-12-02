from pathlib import Path

import pandas as pd

from acquisition.models import (
    AnalysisValidity,
    AudioInfo,
    CalibrationInfo,
    InstrumentInfo,
    MeasurementSession,
)


class XlsxReader:
    def __init__(self, path):
        self.path = Path(path)

    # ------------------------------------------------------------
    # Feuilles
    # ------------------------------------------------------------

    def get_sheet_names(self):
        workbook = pd.ExcelFile(
            self.path,
            engine="openpyxl"
        )
        return workbook.sheet_names

    def read_markers(self):
        try:
            return pd.read_excel(
                self.path,
                sheet_name="Marqueurs"
            )
        except Exception:
            return pd.DataFrame()

    def read_broadband(self):
        try:
            return pd.read_excel(
                self.path,
                sheet_name="Enreg., Bde large"
            )
        except Exception:
            return pd.DataFrame()

    def read_spectra(self):
        try:
            return pd.read_excel(
                self.path,
                sheet_name="Enreg., Spectres"
            )
        except Exception:
            return pd.DataFrame()

    def read_setup(self):
        """
        Retourne la feuille Setup sous forme de dictionnaire
        clé = nom du champ
        valeur = contenu
        """

        df = pd.read_excel(
            self.path,
            sheet_name="Setup"
        )

        if df.empty:
            return {}

        return df.iloc[0].to_dict()
    
    def read_total_broadband(self):
        try:
            return pd.read_excel(
                self.path,
                sheet_name="Total BL",
                engine="openpyxl",
            )
        except (ValueError, OSError):
            return pd.DataFrame()


    def read_total_spectra(self):
        try:
            return pd.read_excel(
                self.path,
                sheet_name="Total Spectres",
                engine="openpyxl",
            )
        except (ValueError, OSError):
            return pd.DataFrame()


    # ------------------------------------------------------------
    # Extraction des métadonnées
    # ------------------------------------------------------------

    def extract_instrument_info(self, setup):
        return InstrumentInfo(
            project_name=setup.get("Nom du Projet"),

            instrument_type=setup.get(
                "[Système] Référence Appareil"
            ),

            instrument_serial=str(
                setup.get("[Système] No. de série")
            )
            if setup.get("[Système] No. de série") is not None
            else None,

            microphone_type=setup.get(
                "[Capteur] Réf. du Microph."
            ),

            microphone_serial=str(
                setup.get("[Capteur] No. série")
            )
            if setup.get("[Capteur] No. série") is not None
            else None,

            nominal_sensitivity_mv_pa=setup.get(
                "[Capteur] Sensibilité nominale"
            ),

            microphone_description=setup.get(
                "[Capteur] Descriptif"
            ),

            field_correction=setup.get(
                "[Entrée] Correction de champ"
            ),

            windscreen_correction=setup.get(
                "[Entrée] Correction Ecran antivent"
            ),
        )

    def extract_calibration_info(self, setup):
        return CalibrationInfo(
            calibration_datetime=str(
                setup.get("[Calibrage] Horodat. Calib.")
            )
            if setup.get("[Calibrage] Horodat. Calib.")
            is not None
            else None,

            calibration_sensitivity_mv_pa=setup.get(
                "[Calibrage] Sensibilité"
            ),

            sensitivity_unit=setup.get(
                "[Calibrage] Unité"
            ),

            calibration_type=setup.get(
                "[Calibrage] Type de calibrage"
            ),

            deviation_from_initial_db=setup.get(
                "[Calibrage] Ecart avec Initial"
            ),

            deviation_from_previous_db=setup.get(
                "[Calibrage] Ecart avec Précédent"
            ),
        )

    def extract_audio_info(self, setup):
        bit_depth = setup.get(
            "[Enregistrement Signal] Résolution"
        )

        if isinstance(bit_depth, str):
            bit_depth = (
                bit_depth.replace("bits", "")
                .strip()
            )

            try:
                bit_depth = int(bit_depth)
            except ValueError:
                bit_depth = None

        auto_gain = setup.get(
            "[Enregistrement Signal] Gain automatique"
        )

        if isinstance(auto_gain, str):
            auto_gain = (
                auto_gain.lower()
                == "oui"
            )

        return AudioInfo(
            sample_rate=0,      # rempli par wav_reader
            channels=0,         # rempli par wav_reader
            duration_seconds=0, # rempli par wav_reader

            bit_depth=bit_depth,

            weighting=setup.get(
                "[Enregistrement Signal] Signal enregistré"
            ),

            auto_gain=auto_gain,

            recording_quality=setup.get(
                "[Enregistrement Signal] Qualité Enreg."
            ),

            recording_peak_level_db=setup.get(
                "[Enregistrement Signal] Niv. crête enregist."
            ),
        )

    # ------------------------------------------------------------
    # Validation
    # ------------------------------------------------------------

    def build_validity(
        self,
        setup,
        spectra_df
    ):
        weighting = setup.get(
            "[Enregistrement Signal] Signal enregistré"
        )

        auto_gain = setup.get(
            "[Enregistrement Signal] Gain automatique"
        )

        calibration = setup.get(
            "[Calibrage] Sensibilité"
        )

        has_spectra = not spectra_df.empty

        is_z_weighted = False

        if isinstance(weighting, str):
            is_z_weighted = (
                "z" in weighting.lower()
            )

        auto_gain_disabled = (
            str(auto_gain).lower() == "non"
        )

        has_calibration = (
            calibration is not None
        )

        return AnalysisValidity(
            ni9801_available=has_spectra,

            iso2007_available=(
                has_calibration
                and is_z_weighted
            ),

            iso2017_available=(
                has_calibration
                and is_z_weighted
            ),

            has_wav=False,  # rempli plus tard

            has_third_octave_spectrum=has_spectra,

            has_calibration=has_calibration,

            has_z_weighted_signal=is_z_weighted,

            auto_gain_disabled=auto_gain_disabled,
        )

    # ------------------------------------------------------------
    # Session complète
    # ------------------------------------------------------------

    def create_session(self):
        setup = self.read_setup()

        markers = self.read_markers()
        broadband = self.read_broadband()
        spectra = self.read_spectra()

        instrument = self.extract_instrument_info(
            setup
        )

        calibration = self.extract_calibration_info(
            setup
        )

        audio = self.extract_audio_info(
            setup
        )

        validity = self.build_validity(
            setup,
            spectra
        )

        total_broadband = self.read_total_broadband()
        total_spectra = self.read_total_spectra()

        return MeasurementSession(
            xlsx_path=self.path,
            instrument=instrument,
            calibration=calibration,
            audio=audio,
            validity=validity,
            setup=setup,
            markers=markers,
            broadband=broadband,
            spectra=spectra,
            total_broadband=total_broadband,
            total_spectra=total_spectra,
        )
