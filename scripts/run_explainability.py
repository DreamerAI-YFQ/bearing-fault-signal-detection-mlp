#!/usr/bin/env python3
"""Run explainability analysis on the trained DANN model.

Performs gradient-based feature importance, LIME, and SHAP analysis.
"""

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from config import CHECKPOINT_DIR, OUTPUT_DIR
from src.explainability import ExplainabilityAnalyzer


def main():
    parser = argparse.ArgumentParser(description="Run explainability analysis")
    parser.add_argument("--model", "-m", default=str(CHECKPOINT_DIR / "best_dann_model.pth"),
                        help="Path to trained DANN model weights")
    parser.add_argument("--data", "-d", default=str(CHECKPOINT_DIR / "preprocessed_domain_data.pkl"),
                        help="Path to preprocessed domain data (.pkl)")
    parser.add_argument("--method", choices=["gradient", "lime", "shap", "all"], default="all",
                        help="Explainability method to use")

    args = parser.parse_args()

    analyzer = ExplainabilityAnalyzer(model_path=args.model, data_path=args.data)
    analyzer.load_model_and_data()

    results = {}

    if args.method in ("gradient", "all"):
        print("\n=== Gradient-based Feature Importance ===")
        results["feature_importance"] = analyzer.analyze_feature_importance()
        print(results["feature_importance"].head(10))

    if args.method in ("lime", "all"):
        print("\n=== LIME Explanations ===")
        results["lime_analysis"] = analyzer.analyze_lime_explanations()
        print(f"Average fidelity: {results['lime_analysis']['average_fidelity']:.4f}")
        print(f"High fidelity rate (>0.95): {results['lime_analysis']['high_fidelity_rate']:.2%}")

    if args.method in ("shap", "all"):
        print("\n=== SHAP Explanations ===")
        results["shap_analysis"] = analyzer.analyze_shap_explanations()
        print(f"Average confidence: {results['shap_analysis']['average_confidence']:.4f}")
        print(f"Axiom verification: {results['shap_analysis']['axiom_verification']}")

    print("\nExplainability analysis completed.")
    return results


if __name__ == "__main__":
    main()
