#!/usr/bin/env python3
"""Resample bearing vibration signals from 12kHz to 32kHz.

Uses cubic spline interpolation to upsample signals while preserving
transient impact features characteristic of bearing faults.
"""

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import pandas as pd
import numpy as np

from config import ORIGINAL_SAMPLING_FREQ, SAMPLING_FREQ, SIGNAL_DURATION, OUTPUT_DIR
from src.feature_extraction import SignalResampler


def resample_xlsx_signals(input_file, output_path, signal_columns=None):
    """Resample signal columns from an xlsx file.

    Args:
        input_file: Path to input xlsx file.
        output_path: Path to output CSV file.
        signal_columns: List of column names to resample. If None, auto-detects.
    """
    print(f"Reading: {input_file}")
    df = pd.read_excel(input_file)
    print(f"Data shape: {df.shape}")

    # Auto-detect signal columns if not specified
    if signal_columns is None:
        metadata_cols = {"Time", "RPM", "Main_Folder", "Sub_Folder", "File_Name", "Main_Identifier"}
        signal_columns = [col for col in df.columns if col not in metadata_cols]

    print(f"Resampling {len(signal_columns)} signal columns")

    resampler = SignalResampler(
        original_fs=ORIGINAL_SAMPLING_FREQ,
        target_fs=SAMPLING_FREQ,
        duration=SIGNAL_DURATION,
    )

    resampled_data, target_length = resampler.resample_dataframe_signals(df, signal_columns)

    # Build output DataFrame with metadata
    t_target = np.linspace(0, SIGNAL_DURATION, target_length, endpoint=False)
    result_data = {"Time": t_target}

    if "RPM" in df.columns:
        result_data["RPM"] = np.full(target_length, df["RPM"].iloc[0])

    result_data.update(resampled_data)
    result_df = pd.DataFrame(result_data)
    result_df.to_csv(output_path, index=False)

    print(f"Resampled data saved to {output_path}")
    print(f"Original: {len(df)} points ({ORIGINAL_SAMPLING_FREQ}Hz)")
    print(f"Resampled: {target_length} points ({SAMPLING_FREQ}Hz)")
    print(f"Upsampling ratio: {SAMPLING_FREQ / ORIGINAL_SAMPLING_FREQ:.1f}x")


def main():
    parser = argparse.ArgumentParser(description="Resample bearing vibration signals")
    parser.add_argument("--input", "-i", required=True, help="Input xlsx file path")
    parser.add_argument("--output", "-o", default=None, help="Output CSV path")
    parser.add_argument("--original-fs", type=int, default=ORIGINAL_SAMPLING_FREQ,
                        help="Original sampling frequency (Hz)")
    parser.add_argument("--target-fs", type=int, default=SAMPLING_FREQ,
                        help="Target sampling frequency (Hz)")
    parser.add_argument("--duration", type=float, default=SIGNAL_DURATION,
                        help="Signal duration in seconds")

    args = parser.parse_args()

    output = args.output or str(OUTPUT_DIR / "resampled_signals.csv")
    resample_xlsx_signals(args.input, output)


if __name__ == "__main__":
    main()
