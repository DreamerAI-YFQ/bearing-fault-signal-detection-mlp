"""Centralized configuration for the bearing fault diagnosis project."""

import os
from pathlib import Path

# Project root directory
PROJECT_ROOT = Path(__file__).resolve().parent

# Data paths
DATA_DIR = PROJECT_ROOT / "data"
OUTPUT_DIR = PROJECT_ROOT / "outputs"
CHECKPOINT_DIR = PROJECT_ROOT / "checkpoints"

# Bearing parameters (CWRU dataset)
BEARING_PARAMS = {
    "DE": {  # SKF6205 - Drive End
        "num_balls": 9,
        "ball_diameter": 0.3126,   # inches
        "pitch_diameter": 1.537,   # inches
        "contact_angle": 0,        # degrees
    },
    "FE": {  # SKF6203 - Fan End
        "num_balls": 9,
        "ball_diameter": 0.2656,   # inches
        "pitch_diameter": 1.122,   # inches
        "contact_angle": 0,        # degrees
    },
}

# Signal processing
SAMPLING_FREQ = 32000       # Hz (target sampling rate after resampling)
ORIGINAL_SAMPLING_FREQ = 12000  # Hz (original CWRU 12kHz data)
WINDOW_SIZE = 2048
STEP_SIZE = 1024
DEFAULT_RPM = 1796
TARGET_DOMAIN_RPM = 600

# Fault labels
FAULT_LABELS = ["B", "IR", "N", "OR"]  # Ball, Inner Race, Normal, Outer Race
NUM_CLASSES = 4

# MLP model
MLP_HIDDEN_DIMS = [64, 128, 64, 32]
MLP_DROPOUT_RATE = 0.3
MLP_LEARNING_RATE = 0.001
MLP_WEIGHT_DECAY = 1e-5
MLP_EPOCHS = 100
MLP_BATCH_SIZE = 32
MLP_PATIENCE = 20

# DANN model
DANN_FEATURE_DIMS = [128, 256, 128]
DANN_CLASS_HIDDEN = 64
DANN_DOMAIN_HIDDEN = 64
DANN_DROPOUT_RATE = 0.3
DANN_LEARNING_RATE = 0.001
DANN_WEIGHT_DECAY = 1e-5
DANN_EPOCHS = 100
DANN_BATCH_SIZE = 64
DANN_PATIENCE = 20

# Data split ratios
TEST_SIZE = 0.15
VAL_SIZE = 0.176  # of remaining after test split (~15% of total)

# Resampling
RESAMPLING_METHOD = "cubic"  # cubic spline interpolation
SIGNAL_DURATION = 8          # seconds

# Ensure directories exist
os.makedirs(DATA_DIR, exist_ok=True)
os.makedirs(OUTPUT_DIR, exist_ok=True)
os.makedirs(CHECKPOINT_DIR, exist_ok=True)
