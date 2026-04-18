"""Bearing characteristic frequency calculations for CWRU dataset."""

from config import BEARING_PARAMS


def calculate_bearing_frequencies(rpm, sensor_position="DE"):
    """Calculate bearing characteristic fault frequencies.

    Args:
        rpm: Rotational speed in revolutions per minute.
        sensor_position: Sensor location, either 'DE' (drive end) or 'FE' (fan end).

    Returns:
        dict: Mapping of frequency names to their values in Hz, including harmonics.
    """
    if sensor_position not in BEARING_PARAMS:
        sensor_position = "DE"

    params = BEARING_PARAMS[sensor_position]
    n = params["num_balls"]
    d = params["ball_diameter"]
    D = params["pitch_diameter"]

    fr = rpm / 60.0  # rotational frequency (Hz)

    frequencies = {
        "FR_Amplitude": fr,
        "FR_2x_Amplitude": 2 * fr,
        "FR_3x_Amplitude": 3 * fr,
        "BPFO_Amplitude": fr * (n / 2) * (1 - d / D),
        "BPFO_2x_Amplitude": 2 * fr * (n / 2) * (1 - d / D),
        "BPFO_3x_Amplitude": 3 * fr * (n / 2) * (1 - d / D),
        "BPFI_Amplitude": fr * (n / 2) * (1 + d / D),
        "BPFI_3x_Amplitude": 3 * fr * (n / 2) * (1 + d / D),
        "BSF_Amplitude": fr * (D / d) * (1 - (d / D) ** 2),
        "BSF_2x_Amplitude": 2 * fr * (D / d) * (1 - (d / D) ** 2),
        "BSF_3x_Amplitude": 3 * fr * (D / d) * (1 - (d / D) ** 2),
        "FTF_Amplitude": (fr / 2) * (1 - d / D),
    }

    return frequencies
