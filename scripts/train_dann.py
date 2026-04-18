#!/usr/bin/env python3
"""Train the DANN domain-adversarial transfer learning model.

Preprocesses source and target domain data, trains a DANN model,
predicts target domain labels, and saves results.
"""

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import numpy as np
import pandas as pd

from config import DATA_DIR, CHECKPOINT_DIR, OUTPUT_DIR
from src.preprocessing import DomainDataPreprocessor
from src.training import DANNTrainer


def create_prediction_report(predictions, probabilities, sample_ids, class_names):
    """Create a DataFrame with prediction results and confidence scores.

    Args:
        predictions: Array of predicted class indices.
        probabilities: Array of class probability vectors.
        sample_ids: Sample identifiers.
        class_names: List of class name strings.

    Returns:
        pd.DataFrame: Prediction report.
    """
    predicted_labels = [class_names[pred] for pred in predictions]

    results_df = pd.DataFrame({
        "sample_id": sample_ids if sample_ids is not None else range(len(predictions)),
        "predicted_label": predicted_labels,
        "predicted_class_id": predictions,
        "confidence": np.max(probabilities, axis=1),
    })

    for i, class_name in enumerate(class_names):
        results_df[f"prob_{class_name}"] = probabilities[:, i]

    print("Prediction distribution:")
    for class_name in class_names:
        count = sum(results_df["predicted_label"] == class_name)
        percentage = count / len(results_df) * 100
        print(f"  {class_name}: {count} samples ({percentage:.1f}%)")

    return results_df


def main():
    parser = argparse.ArgumentParser(description="Train DANN transfer learning model")
    parser.add_argument("--source-data", default=str(DATA_DIR / "balanced_bearing_dataset.csv"),
                        help="Path to source domain CSV")
    parser.add_argument("--target-data", default=str(DATA_DIR / "target_features_DE.xlsx"),
                        help="Path to target domain Excel file")
    parser.add_argument("--epochs", type=int, default=100, help="Maximum training epochs")
    parser.add_argument("--batch-size", type=int, default=64, help="Batch size")
    parser.add_argument("--lr", type=float, default=0.001, help="Learning rate")
    parser.add_argument("--checkpoint", default=str(CHECKPOINT_DIR / "best_dann_model.pth"),
                        help="Path to save best model weights")
    parser.add_argument("--preprocessed-data", default=str(CHECKPOINT_DIR / "preprocessed_domain_data.pkl"),
                        help="Path to save/load preprocessed data")
    parser.add_argument("--skip-preprocess", action="store_true",
                        help="Skip preprocessing and load from --preprocessed-data")

    args = parser.parse_args()

    if args.skip_preprocess:
        print("Loading preprocessed data...")
        data_dict = DomainDataPreprocessor.load_preprocessed_data(args.preprocessed_data)
    else:
        print("Preprocessing data...")
        preprocessor = DomainDataPreprocessor()
        preprocessor.load_data(args.source_data, args.target_data)
        preprocessor.identify_common_features()

        source_data = preprocessor.preprocess_source_domain()
        target_data = preprocessor.preprocess_target_domain()
        preprocessor.save_preprocessed_data(source_data, target_data, args.preprocessed_data)

        data_dict = {
            "source_data": source_data,
            "target_data": target_data,
            "feature_columns": preprocessor.feature_columns,
            "label_encoder": preprocessor.label_encoder,
            "scaler": preprocessor.scaler,
        }

    input_dim = len(data_dict["feature_columns"])
    print(f"Feature dimensions: {input_dim}")

    trainer = DANNTrainer(input_dim=input_dim, num_classes=4)

    print("\nTraining DANN model...")
    trainer.train(
        source_data=data_dict["source_data"],
        target_data=data_dict["target_data"],
        epochs=args.epochs,
        batch_size=args.batch_size,
        lr=args.lr,
        checkpoint_path=args.checkpoint,
    )

    print("\nPredicting target domain labels...")
    target_results = trainer.predict_target_domain(data_dict["target_data"])

    results_df = create_prediction_report(
        target_results["predictions"],
        target_results["probabilities"],
        data_dict["target_data"].get("sample_ids"),
        data_dict["label_encoder"].classes_,
    )

    output_path = str(OUTPUT_DIR / "target_domain_predictions.csv")
    results_df.to_csv(output_path, index=False)
    print(f"\nResults saved to {output_path}")
    print(f"Average confidence: {results_df['confidence'].mean():.3f}")

    # Plot training history
    trainer.plot_training_history()


if __name__ == "__main__":
    main()
