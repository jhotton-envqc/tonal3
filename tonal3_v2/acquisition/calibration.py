import numpy as np

from acquisition.models import MeasurementSession


REFERENCE_PRESSURE_PA = 20e-6


class CalibrationError(Exception):
    pass


class SignalCalibrator:
    """
    Calibration temporaire.

    À ce stade du projet, les WAV bruts du B&K 2250
    sont considérés comme valides pour les analyses
    fréquentielles (FFT, ISO, tonalités).

    Cependant, la relation exacte entre l'amplitude
    numérique et les niveaux SPL absolus n'a pas encore
    été validée.

    Le module fournit donc uniquement une conversion
    relative basée sur la sensibilité du microphone.
    """

    def __init__(self, session: MeasurementSession):
        self.session = session

    # ---------------------------------------------------------
    # Vérifications
    # ---------------------------------------------------------

    def validate(self):

        if self.session.signal is None:
            raise CalibrationError(
                "Aucun signal disponible."
            )

        if self.session.calibration is None:
            raise CalibrationError(
                "Aucune information de calibration."
            )

    # ---------------------------------------------------------
    # Sensibilité
    # ---------------------------------------------------------

    @property
    def sensitivity_mv_pa(self):

        calibration = self.session.calibration

        if calibration is None:
            return None

        return (
            calibration.calibration_sensitivity_mv_pa
        )

    @property
    def sensitivity_v_pa(self):

        value = self.sensitivity_mv_pa

        if value is None:
            return None

        return value / 1000.0

    # ---------------------------------------------------------
    # Conversion signal -> pression relative
    # ---------------------------------------------------------

    def signal_to_pressure(self):

        self.validate()

        sensitivity = self.sensitivity_v_pa

        if (
            sensitivity is None
            or sensitivity <= 0
        ):
            raise CalibrationError(
                "Sensibilité invalide."
            )

        return (
            self.session.signal
            / sensitivity
        )

    # ---------------------------------------------------------
    # RMS
    # ---------------------------------------------------------

    @staticmethod
    def rms(signal):

        signal = np.asarray(signal)

        return np.sqrt(
            np.mean(
                np.square(signal)
            )
        )

 