"""Unified feature extraction for bearing vibration signals.

Extracts time-domain, frequency-domain, wavelet-domain, and STFT features
from sliding windows of vibration data.
"""

import numpy as np
from scipy.fft import fft
from scipy import stats, signal
import pywt
import warnings

from config import SAMPLING_FREQ, BEARING_PARAMS
from .bearing_params import calculate_bearing_frequencies

warnings.filterwarnings("ignore")


def _get_amplitude_at_freq(target_freq, freq_axis, amplitude_spectrum):
    """Return the amplitude at the frequency closest to target_freq."""
    if len(freq_axis) == 0 or len(amplitude_spectrum) == 0:
        return 0.0
    idx = np.argmin(np.abs(freq_axis - target_freq))
    return amplitude_spectrum[idx]


def extract_time_domain_features(window):
    """Extract time-domain statistical features from a signal window.

    Features: Mean, Std, RMS, Peak, Peak-to-Peak, Skewness, Kurtosis,
    Shape_Factor, Crest_Factor, Impulse_Factor, Clearance_Factor.
    """
    window = np.asarray(window)

    mean = np.mean(window)
    std = np.std(window)
    rms = np.sqrt(np.mean(window ** 2))
    peak = np.max(np.abs(window))
    peak_to_peak = np.max(window) - np.min(window)

    skewness = stats.skew(window)
    kurtosis = stats.kurtosis(window)

    mean_abs = np.mean(np.abs(window))
    shape_factor = rms / mean_abs if mean_abs > 0 else 0
    crest_factor = peak / rms if rms > 0 else 0
    impulse_factor = peak / mean_abs if mean_abs > 0 else 0

    mean_sqrt_abs = np.mean(np.sqrt(np.abs(window))) ** 2
    clearance_factor = peak / mean_sqrt_abs if mean_sqrt_abs > 0 else 0

    return {
        "Mean": mean,
        "Std": std,
        "RMS": rms,
        "Peak": peak,
        "Peak-to-Peak": peak_to_peak,
        "Skewness": skewness,
        "Kurtosis": kurtosis,
        "Shape_Factor": shape_factor,
        "Crest_Factor": crest_factor,
        "Impulse_Factor": impulse_factor,
        "Clearance_Factor": clearance_factor,
    }


def extract_frequency_domain_features(window, bearing_freqs):
    """Extract frequency-domain features from a signal window.

    Includes bearing characteristic frequency amplitudes (with harmonics)
    and spectral statistics (Centroid, Spread, Entropy).
    """
    features = {}

    N = len(window)
    yf = fft(window)
    xf = np.linspace(0.0, SAMPLING_FREQ / 2, N // 2)
    amplitude_spectrum = 2.0 / N * np.abs(yf[0:N // 2])

    for freq_name, freq_value in bearing_freqs.items():
        features[freq_name] = _get_amplitude_at_freq(freq_value, xf, amplitude_spectrum)

    if np.sum(amplitude_spectrum) > 0:
        spectral_centroid = np.sum(xf * amplitude_spectrum) / np.sum(amplitude_spectrum)
        spectral_spread = np.sqrt(
            np.sum(((xf - spectral_centroid) ** 2) * amplitude_spectrum)
            / np.sum(amplitude_spectrum)
        )
        normalized_spectrum = amplitude_spectrum / np.sum(amplitude_spectrum)
        normalized_spectrum = normalized_spectrum[normalized_spectrum > 0]
        spectral_entropy = -np.sum(normalized_spectrum * np.log2(normalized_spectrum))
    else:
        spectral_centroid = 0
        spectral_spread = 0
        spectral_entropy = 0

    features["Spectral_Centroid"] = spectral_centroid
    features["Spectral_Spread"] = spectral_spread
    features["Spectral_Entropy"] = spectral_entropy

    return features


def extract_wavelet_features(window):
    """Extract wavelet-domain features (CWT + DWT)."""
    features = {}

    try:
        # Continuous Wavelet Transform
        scales = np.arange(1, 32)
        coeffs, _ = pywt.cwt(window, scales, "morl")
        cwt_abs = np.abs(coeffs)
        features["CWT_Mean"] = np.mean(cwt_abs)
        features["CWT_Std"] = np.std(cwt_abs)

        # Discrete Wavelet Transform
        coeffs_dwt = pywt.wavedec(window, "db4", level=5)
        energies = [np.sum(c ** 2) for c in coeffs_dwt]
        total_energy = sum(energies)

        if total_energy > 0:
            energy_ratios = [e / total_energy for e in energies if e > 0]
            features["Wavelet_Entropy"] = (
                -sum(er * np.log2(er) for er in energy_ratios)
                if energy_ratios
                else 0
            )
            features["Wavelet_Energy"] = total_energy

            detail_coeffs = np.concatenate(coeffs_dwt[1:])
            features["Wavelet_Kurtosis"] = stats.kurtosis(detail_coeffs)
            features["Wavelet_Skewness"] = stats.skew(detail_coeffs)
        else:
            features["Wavelet_Entropy"] = 0
            features["Wavelet_Energy"] = 0
            features["Wavelet_Kurtosis"] = 0
            features["Wavelet_Skewness"] = 0

    except Exception:
        features["CWT_Mean"] = 0
        features["CWT_Std"] = 0
        features["Wavelet_Entropy"] = 0
        features["Wavelet_Energy"] = 0
        features["Wavelet_Kurtosis"] = 0
        features["Wavelet_Skewness"] = 0

    return features


def extract_stft_features(window):
    """Extract Short-Time Fourier Transform features (Spectral Flux & Flatness)."""
    features = {}

    try:
        f, t, Zxx = signal.stft(window, fs=SAMPLING_FREQ, nperseg=256)
        stft_magnitude = np.abs(Zxx)

        # Spectral Flux
        if stft_magnitude.shape[1] > 1:
            flux = np.mean(np.sum(np.diff(stft_magnitude, axis=1) ** 2, axis=0))
            features["STFT_Spectral_Flux"] = flux
        else:
            features["STFT_Spectral_Flux"] = 0

        # Spectral Flatness (geometric mean / arithmetic mean)
        stft_mean = np.mean(stft_magnitude, axis=1)
        stft_mean_nonzero = stft_mean[stft_mean > 0]

        if len(stft_mean_nonzero) > 0:
            geometric_mean = np.exp(np.mean(np.log(stft_mean_nonzero)))
            arithmetic_mean = np.mean(stft_mean_nonzero)
            features["STFT_Spectral_Flatness"] = (
                geometric_mean / arithmetic_mean if arithmetic_mean > 0 else 0
            )
        else:
            features["STFT_Spectral_Flatness"] = 0

    except Exception:
        features["STFT_Spectral_Flux"] = 0
        features["STFT_Spectral_Flatness"] = 0

    return features


class FeatureExtractor:
    """High-level feature extractor that combines all feature types."""

    def __init__(self, sampling_freq=SAMPLING_FREQ):
        self.sampling_freq = sampling_freq

    def extract_all_features(self, window, rpm, sensor_position="DE",
                             load=0, fault_size=0):
        """Extract the full feature vector from a signal window.

        Args:
            window: 1-D array of vibration signal samples.
            rpm: Rotational speed in RPM.
            sensor_position: 'DE' or 'FE'.
            load: Load value (metadata).
            fault_size: Fault size value (metadata).

        Returns:
            dict: Combined feature dictionary including metadata fields.
        """
        features = {
            "Load": load,
            "Sensor_Position": sensor_position,
            "Fault_Size": fault_size,
            "Sensor_Position_encoded": 0 if sensor_position == "DE" else 1,
        }

        bearing_freqs = calculate_bearing_frequencies(rpm, sensor_position)

        features.update(extract_time_domain_features(window))
        features.update(extract_frequency_domain_features(window, bearing_freqs))
        features.update(extract_wavelet_features(window))
        features.update(extract_stft_features(window))

        return features

    def process_signal(self, signal_data, rpm, sensor_position="DE",
                       load=0, fault_size=0, window_size=2048, step_size=1024):
        """Slide a window over a signal and extract features from each segment.

        Args:
            signal_data: 1-D array of raw vibration signal.
            rpm: Rotational speed in RPM.
            sensor_position: 'DE' or 'FE'.
            load: Load value.
            fault_size: Fault size value.
            window_size: Window length in samples.
            step_size: Step size in samples.

        Returns:
            list[dict]: List of feature dictionaries, one per window.
        """
        all_features = []
        for i in range(0, len(signal_data) - window_size + 1, step_size):
            window = signal_data[i : i + window_size]
            features = self.extract_all_features(
                window, rpm, sensor_position, load, fault_size
            )
            all_features.append(features)
        return all_features
