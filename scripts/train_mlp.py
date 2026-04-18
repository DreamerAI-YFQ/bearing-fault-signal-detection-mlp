#!/usr/bin/env python3
"""Train the MLP bearing fault classifier.

Loads a balanced bearing dataset CSV, trains an MLP with early stopping,
and evaluates on the held-out test set.
"""

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from config import DATA_DIR, CHECKPOINT_DIR, OUTPUT_DIR
from src.training import MLPTrainer


def main():
    parser = argparse.ArgumentParser(description="Train MLP bearing fault classifier")
    parser.add_argument("--data", "-d", default=str(DATA_DIR / "balanced_bearing_dataset.csv"),
                        help="Path to balanced bearing dataset CSV")
    parser.add_argument("--epochs", type=int, default=100, help="Maximum training epochs")
    parser.add_argument("--batch-size", type=int, default=32, help="Batch size")
    parser.add_argument("--lr", type=float, default=0.001, help="Learning rate")
    parser.add_argument("--checkpoint", default=str(CHECKPOINT_DIR / "best_mlp_model.pth"),
                        help="Path to save best model weights")

    args = parser.parse_args()

    trainer = MLPTrainer(lr=args.lr)

    print("Loading and preprocessing data...")
    X_train, X_val, X_test, y_train, y_val, y_test, feature_columns = \
        trainer.prepare_data(args.data)

    print(f"Feature dimensions: {X_train.shape[1]}")
    print(f"Training samples: {len(X_train)}")
    print(f"Validation samples: {len(X_val)}")
    print(f"Test samples: {len(X_test)}")

    print("\nBuilding model...")
    trainer.build_model()

    print("\nTraining...")
    trainer.train(X_train, X_val, y_train, y_val,
                  epochs=args.epochs, batch_size=args.batch_size,
                  checkpoint_path=args.checkpoint)

    print("\nEvaluating on test set...")
    results = trainer.evaluate(X_test, y_test)

    print(f"\nFinal test accuracy: {results['accuracy']:.4f}")


if __name__ == "__main__":
    main()
