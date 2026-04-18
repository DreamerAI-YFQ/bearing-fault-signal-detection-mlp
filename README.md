# Bearing Fault Diagnosis with Domain-Adversarial Transfer Learning

A complete pipeline for bearing fault diagnosis using the CWRU (Case Western Reserve University) bearing dataset. The project implements feature extraction, MLP classification, and DANN-based domain adaptation for cross-domain fault diagnosis with explainability analysis.

## Project Structure

```
bearing-fault-diagnosis/
├── config.py                      # Centralized configuration
├── requirements.txt               # Python dependencies
├── README.md                      # This file
├── .gitignore
├── data/                          # Dataset directory (gitignored)
├── src/
│   ├── feature_extraction/
│   │   ├── bearing_params.py      # Bearing characteristic frequency calculations
│   │   ├── feature_extractor.py   # Time/frequency/wavelet/STFT feature extraction
│   │   └── signal_resampler.py    # Signal resampling (12kHz → 32kHz)
│   ├── preprocessing/
│   │   └── domain_preprocessor.py # Source/target domain data preprocessing
│   ├── models/
│   │   ├── mlp_classifier.py      # MLP classification network
│   │   └── dann_model.py          # DANN (Domain-Adversarial Neural Network)
│   ├── training/
│   │   ├── mlp_trainer.py         # MLP training with early stopping
│   │   └── dann_trainer.py        # DANN training with gradient reversal
│   └── explainability/
│       └── analysis.py            # Gradient/LIME/SHAP explainability
├── scripts/
│   ├── extract_features.py        # Feature extraction entry point
│   ├── resample_signals.py        # Signal resampling entry point
│   ├── train_mlp.py              # MLP training entry point
│   ├── train_dann.py             # DANN training entry point
│   └── run_explainability.py     # Explainability analysis entry point
└── checkpoints/                   # Saved model weights (gitignored)
```

## Features

### Feature Extraction
- **Time-domain**: Mean, Std, RMS, Peak, Peak-to-Peak, Skewness, Kurtosis, Shape Factor, Crest Factor, Impulse Factor, Clearance Factor
- **Frequency-domain**: Bearing characteristic frequencies (BPFO, BPFI, BSF, FTF) with harmonics, Spectral Centroid, Spectral Spread, Spectral Entropy
- **Wavelet-domain**: CWT Mean/Std, DWT Entropy/Energy/Kurtosis/Skewness
- **STFT-domain**: Spectral Flux, Spectral Flatness

### Models
- **MLP Classifier**: 4-layer MLP (64→128→64→32) with BatchNorm and Dropout
- **DANN**: Domain-Adversarial Neural Network with Gradient Reversal Layer for unsupervised domain adaptation

### Explainability
- Gradient-based feature importance
- LIME (Local Interpretable Model-agnostic Explanations)
- SHAP (SHapley Additive exPlanations) with axiom verification

## Bearing Parameters

| Parameter | Drive End (DE) - SKF6205 | Fan End (FE) - SKF6203 |
|-----------|--------------------------|------------------------|
| Number of balls | 9 | 9 |
| Ball diameter (in) | 0.3126 | 0.2656 |
| Pitch diameter (in) | 1.537 | 1.122 |

## Fault Categories

| Label | Description |
|-------|-------------|
| B | Ball (rolling element) fault |
| IR | Inner race fault |
| N | Normal |
| OR | Outer race fault |

## Installation

```bash
git clone https://github.com/<username>/bearing-fault-diagnosis.git
cd bearing-fault-diagnosis
pip install -r requirements.txt
```

## Usage

### 1. Resample Signals (12kHz → 32kHz)

```bash
python scripts/resample_signals.py --input data/12kHz_signals.xlsx --output data/resampled.csv
```

### 2. Extract Features

From xlsx files (source domain):
```bash
python scripts/extract_features.py --input-dir data/source_signals/ --format xlsx
```

From mat files (target domain):
```bash
python scripts/extract_features.py --input-dir data/target_signals/ --format mat
```

### 3. Train MLP Classifier

```bash
python scripts/train_mlp.py --data data/balanced_bearing_dataset.csv --epochs 100
```

### 4. Train DANN Transfer Learning Model

```bash
python scripts/train_dann.py \
    --source-data data/balanced_bearing_dataset.csv \
    --target-data data/target_features_DE.xlsx \
    --epochs 100
```

### 5. Run Explainability Analysis

```bash
python scripts/run_explainability.py --method all
```

Or run individual methods:
```bash
python scripts/run_explainability.py --method gradient
python scripts/run_explainability.py --method lime
python scripts/run_explainability.py --method shap
```

## Configuration

All hyperparameters and paths are centralized in `config.py`. Key settings:

| Parameter | Default | Description |
|-----------|---------|-------------|
| `SAMPLING_FREQ` | 32000 | Target sampling frequency (Hz) |
| `WINDOW_SIZE` | 2048 | Sliding window size |
| `STEP_SIZE` | 1024 | Sliding window step |
| `MLP_HIDDEN_DIMS` | [64, 128, 64, 32] | MLP hidden layer dimensions |
| `DANN_FEATURE_DIMS` | [128, 256, 128] | DANN feature extractor dimensions |
| `NUM_CLASSES` | 4 | Number of fault categories |

## License

This project is for academic research purposes. The CWRU bearing dataset is publicly available from the [Case Western Reserve University Bearing Data Center](https://engineering.case.edu/bearingdatacenter).
