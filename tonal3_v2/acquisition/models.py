from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import pandas as pd


# ------------------------------------------------------------------
# Instrumentation
# ------------------------------------------------------------------

@dataclass
class InstrumentInfo:
    project_name: str | None = None

    instrument_type: str | None = None
    instrument_serial: str | None = None

    microphone_type: str | None = None
    microphone_serial: str | None = None

    nominal_sensitivity_mv_pa: float | None = None

    microphone_description: str | None = None
    field_correction: str | None = None
    windscreen_correction: str | None = None


# ------------------------------------------------------------------
# Calibration
# ------------------------------------------------------------------

@dataclass
class CalibrationInfo:
    calibration_datetime: str | None = None

    calibration_sensitivity_mv_pa: float | None = None
    sensitivity_unit: str | None = None

    calibration_type: str | None = None

    deviation_from_initial_db: float | None = None
    deviation_from_previous_db: float | None = None


# ------------------------------------------------------------------
# Audio acquisition
# ------------------------------------------------------------------

@dataclass
class AudioInfo:
    sample_rate: int

    channels: int

    duration_seconds: float

    bit_depth: int | None = None

    weighting: str | None = None

    auto_gain: bool | None = None

    recording_quality: str | None = None

    recording_peak_level_db: float | None = None


# ------------------------------------------------------------------
# Validation for analysis methods
# ------------------------------------------------------------------

@dataclass
class AnalysisValidity:
    ni9801_available: bool = False

    iso2007_available: bool = False

    iso2017_available: bool = False

    has_wav: bool = False

    has_third_octave_spectrum: bool = False

    has_calibration: bool = False

    has_z_weighted_signal: bool = False

    auto_gain_disabled: bool = False


# ------------------------------------------------------------------
# Measurement session
# ------------------------------------------------------------------

@dataclass
class MeasurementSession:
    # Source files
    wav_path: Path | None = None
    xlsx_path: Path | None = None

    # Raw signal
    signal: np.ndarray | None = None

    # Metadata
    audio: AudioInfo | None = None
    instrument: InstrumentInfo | None = None
    calibration: CalibrationInfo | None = None

    # Validation status
    validity: AnalysisValidity = field(
        default_factory=AnalysisValidity
    )

    # Raw sheets
    setup: dict = field(default_factory=dict)

    markers: pd.DataFrame = field(
        default_factory=pd.DataFrame
    )

    broadband: pd.DataFrame = field(
        default_factory=pd.DataFrame
    )

    spectra: pd.DataFrame = field(
        default_factory=pd.DataFrame
    )

    # NI 98-01 data
    third_octave_spectrum: pd.DataFrame = field(
        default_factory=pd.DataFrame
    )

    # Optional FFT cache
    fft_frequency: np.ndarray | None = None
    fft_level_db: np.ndarray | None = None

    total_broadband: pd.DataFrame = field(
        default_factory=pd.DataFrame
    )

    total_spectra: pd.DataFrame = field(
        default_factory=pd.DataFrame
    )

    analysis_results: dict = field(
        default_factory=dict
    )