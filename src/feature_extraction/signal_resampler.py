"""Signal resampling from 12kHz to 32kHz using cubic spline interpolation."""

import numpy as np
from scipy import interpolate

from config import ORIGINAL_SAMPLING_FREQ, SAMPLING_FREQ, SIGNAL_DURATION


class SignalResampler:
    """Resample vibration signals from original sampling rate to target rate."""

    def __init__(self, original_fs=ORIGINAL_SAMPLING_FREQ,
                 target_fs=SAMPLING_FREQ, duration=SIGNAL_DURATION,
                 method="cubic"):
        self.original_fs = original_fs
        self.target_fs = target_fs
        self.duration = duration
        self.method = method

    def resample(self, signal_data):
        """Resample a single signal using cubic spline interpolation.

        Args:
            signal_data: 1-D array of signal samples at original_fs.

        Returns:
            np.ndarray: Resampled signal at target_fs.
        """
        original_length = len(signal_data)
        t_original = np.linspace(0, self.duration, original_length, endpoint=False)
        target_length = int(self.target_fs * self.duration)
        t_target = np.linspace(0, self.duration, target_length, endpoint=False)

        spline = interpolate.interp1d(
            t_original,
            signal_data,
            kind=self.method,
            bounds_error=False,
            fill_value="extrapolate",
        )
        resampled_signal = spline(t_target)
        return resampled_signal

    def resample_dataframe_signals(self, df, signal_columns):
        """Resample multiple signal columns from a DataFrame.

        Args:
            df: pandas DataFrame containing signal columns.
            signal_columns: list of column names to resample.

        Returns:
            dict: Mapping of column name to resampled signal array.
            int: Target number of samples.
        """
        original_length = len(df)
        t_original = np.linspace(0, self.duration, original_length, endpoint=False)
        target_length = int(self.target_fs * self.duration)
        t_target = np.linspace(0, self.duration, target_length, endpoint=False)

        resampled = {}
        for col in signal_columns:
            original_signal = df[col].values
            spline = interpolate.interp1d(
                t_original,
                original_signal,
                kind=self.method,
                bounds_error=False,
                fill_value="extrapolate",
            )
            resampled[col] = spline(t_target)

        return resampled, target_length
