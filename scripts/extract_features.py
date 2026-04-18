#!/usr/bin/env python3
"""Extract features from bearing vibration signal files.

Supports processing xlsx (source domain) and mat (target domain) files.
Outputs a CSV file with extracted feature vectors per sliding window.
"""

import argparse
import sys
from pathlib import Path

# Add project root to path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import pandas as pd
import numpy as np

from config import SAMPLING_FREQ, WINDOW_SIZE, STEP_SIZE, DEFAULT_RPM, TARGET_DOMAIN_RPM, OUTPUT_DIR
from src.feature_extraction import FeatureExtractor


def process_xlsx_files(input_dir, output_path, rpm=DEFAULT_RPM,
                       window_size=WINDOW_SIZE, step_size=STEP_SIZE):
    """Process all xlsx files in a directory and extract features.

    Args:
        input_dir: Directory containing .xlsx signal files.
        output_path: Path to save the output CSV.
        rpm: Rotational speed in RPM.
        window_size: Sliding window size.
        step_size: Sliding window step.
    """
    input_path = Path(input_dir)
    xlsx_files = sorted(input_path.glob("*.xlsx"))

    if not xlsx_files:
        print(f"No xlsx files found in {input_dir}")
        return

    extractor = FeatureExtractor(sampling_freq=SAMPLING_FREQ)
    all_features = []

    for xlsx_file in xlsx_files:
        print(f"Processing: {xlsx_file.name}")
        df = pd.read_excel(xlsx_file)
        signal_column = df.columns[-1]
        signal_data = df[signal_column].values

        # Determine sensor position from filename
        filename = xlsx_file.name.lower()
        sensor_position = "FE" if "fe" in filename else "DE"

        features = extractor.process_signal(
            signal_data, rpm=rpm, sensor_position=sensor_position,
            window_size=window_size, step_size=step_size,
        )
        all_features.extend(features)
        print(f"  Extracted {len(features)} feature vectors")

    if all_features:
        df_features = pd.DataFrame(all_features)
        df_features.to_csv(output_path, index=False)
        print(f"\nFeatures saved to {output_path}")
        print(f"Shape: {df_features.shape}")


def process_mat_files(input_dir, output_path_de, output_path_fe,
                      rpm=TARGET_DOMAIN_RPM, window_size=WINDOW_SIZE,
                      step_size=STEP_SIZE):
    """Process all .mat files in a directory and extract features.

    Args:
        input_dir: Directory containing .mat signal files.
        output_path_de: Path to save DE sensor features CSV.
        output_path_fe: Path to save FE sensor features CSV.
        rpm: Rotational speed in RPM.
        window_size: Sliding window size.
        step_size: Sliding window step.
    """
    from scipy.io import loadmat

    input_path = Path(input_dir)
    mat_files = sorted(input_path.glob("*.mat"))

    if not mat_files:
        print(f"No .mat files found in {input_dir}")
        return

    extractor = FeatureExtractor(sampling_freq=SAMPLING_FREQ)
    all_features_de = []
    all_features_fe = []

    for mat_file in mat_files:
        print(f"Processing: {mat_file.name}")
        try:
            mat_data = loadmat(mat_file)
            keys = [k for k in mat_data.keys() if not k.startswith("__")]
            if not keys:
                print(f"  Warning: no valid data in {mat_file.name}")
                continue

            vibration_data = mat_data[keys[0]].flatten()

            for sensor_position, feature_list in [("DE", all_features_de), ("FE", all_features_fe)]:
                features = extractor.process_signal(
                    vibration_data, rpm=rpm, sensor_position=sensor_position,
                    window_size=window_size, step_size=step_size,
                )
                feature_list.extend(features)

            print(f"  Extracted {len(all_features_de) + len(all_features_fe)} feature vectors")
        except Exception as e:
            print(f"  Error processing {mat_file.name}: {e}")

    if all_features_de:
        df_de = pd.DataFrame(all_features_de)
        df_de.to_csv(output_path_de, index=False)
        print(f"\nDE features saved to {output_path_de}")
        print(f"Shape: {df_de.shape}")

    if all_features_fe:
        df_fe = pd.DataFrame(all_features_fe)
        df_fe.to_csv(output_path_fe, index=False)
        print(f"\nFE features saved to {output_path_fe}")
        print(f"Shape: {df_fe.shape}")


def main():
    parser = argparse.ArgumentParser(description="Extract features from bearing vibration signals")
    parser.add_argument("--input-dir", "-i", required=True, help="Input directory with signal files")
    parser.add_argument("--output", "-o", default=None, help="Output CSV path")
    parser.add_argument("--format", "-f", choices=["xlsx", "mat"], default="xlsx",
                        help="Input file format (xlsx or mat)")
    parser.add_argument("--rpm", type=int, default=DEFAULT_RPM, help="Rotational speed in RPM")
    parser.add_argument("--window-size", type=int, default=WINDOW_SIZE, help="Window size in samples")
    parser.add_argument("--step-size", type=int, default=STEP_SIZE, help="Step size in samples")

    args = parser.parse_args()

    if args.format == "xlsx":
        output = args.output or str(OUTPUT_DIR / "source_features.csv")
        process_xlsx_files(args.input_dir, output, args.rpm, args.window_size, args.step_size)
    else:
        output_de = args.output or str(OUTPUT_DIR / "target_features_DE.csv")
        output_fe = str(OUTPUT_DIR / "target_features_FE.csv")
        process_mat_files(args.input_dir, output_de, output_fe, args.rpm, args.window_size, args.step_size)


if __name__ == "__main__":
    main()
