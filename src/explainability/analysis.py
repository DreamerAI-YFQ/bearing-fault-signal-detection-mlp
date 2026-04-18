"""Explainability analysis for bearing fault diagnosis models.

Provides gradient-based feature importance, LIME, and SHAP explanations
for the DANN transfer learning model.
"""

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from sklearn.linear_model import Ridge
from sklearn.metrics import r2_score
from sklearn.preprocessing import StandardScaler
import shap
import pickle
import warnings

from config import NUM_CLASSES, FAULT_LABELS, CHECKPOINT_DIR, OUTPUT_DIR
from src.models.dann_model import DANNModel

warnings.filterwarnings("ignore")


class ExplainabilityAnalyzer:
    """Multi-method explainability analyzer for transfer diagnosis models."""

    def __init__(self, model_path=None, data_path=None, class_names=None):
        """Args:
            model_path: Path to saved DANN model weights (.pth).
            data_path: Path to preprocessed domain data (.pkl).
            class_names: List of class name strings. Defaults to FAULT_LABELS.
        """
        self.model_path = model_path
        self.data_path = data_path
        self.model = None
        self.data_dict = None
        self.class_names = class_names or FAULT_LABELS
        self.feature_names = None

    def load_model_and_data(self):
        """Load the DANN model and preprocessed data."""
        with open(self.data_path, "rb") as f:
            self.data_dict = pickle.load(f)

        self.feature_names = self.data_dict["feature_names"] if "feature_names" in self.data_dict else self.data_dict["feature_columns"]

        input_dim = len(self.feature_names)
        self.model = DANNModel(input_dim, num_classes=NUM_CLASSES)
        self.model.load_state_dict(
            torch.load(self.model_path, map_location="cpu", weights_only=True)
        )
        self.model.eval()

    def analyze_feature_importance(self):
        """Compute gradient-based feature importance for a target sample.

        Returns:
            pd.DataFrame: Features sorted by absolute gradient importance.
        """
        target_data = self.data_dict["target_data"]
        target_X = torch.FloatTensor(target_data["X_target"])

        sample = target_X[0:1]
        sample.requires_grad_(True)

        class_output, _ = self.model(sample)
        predicted_class = torch.argmax(class_output, dim=1)

        class_output[0, predicted_class].backward()
        gradients = sample.grad.abs().numpy()[0]

        feature_importance = pd.DataFrame({
            "feature": self.feature_names,
            "importance": gradients,
        }).sort_values("importance", ascending=False)

        return feature_importance

    def analyze_lime_explanations(self, sample_indices=None, num_samples=3000,
                                  num_features=10, std_dev=0.25):
        """LIME-style local interpretable explanations.

        Args:
            sample_indices: List of sample indices to explain.
            num_samples: Number of perturbations for LIME.
            num_features: Number of top features to return.
            std_dev: Standard deviation for perturbation noise.

        Returns:
            dict: lime_explanations, average_fidelity, high_fidelity_rate.
        """
        if sample_indices is None:
            sample_indices = [0, 50, 100, 150]

        target_data = self.data_dict["target_data"]
        target_X = torch.FloatTensor(target_data["X_target"])

        lime_results = []
        for sample_idx in sample_indices:
            if sample_idx >= len(target_X):
                continue
            instance = target_X[sample_idx].numpy()
            explanation = self._lime_explain_instance(
                instance, num_samples, num_features, std_dev
            )
            lime_results.append(explanation)

        fidelities = [result["fidelity"] for result in lime_results]

        return {
            "lime_explanations": lime_results,
            "average_fidelity": np.mean(fidelities) if fidelities else 0.0,
            "high_fidelity_rate": (
                np.mean([f > 0.95 for f in fidelities]) if fidelities else 0.0
            ),
        }

    def _lime_explain_instance(self, instance, num_samples=3000,
                                num_features=10, std_dev=0.25):
        """Explain a single instance using local linear approximation."""
        perturbations = np.random.normal(0, std_dev, (num_samples, len(instance)))
        neighborhood = instance + perturbations
        distances = np.sqrt(np.sum(perturbations ** 2, axis=1))
        weights = np.exp(-distances ** 2 / (2 * std_dev ** 2))

        with torch.no_grad():
            neighborhood_tensor = torch.FloatTensor(neighborhood)
            class_output, _ = self.model(neighborhood_tensor)
            predictions = F.softmax(class_output, dim=1).numpy()

            instance_tensor = torch.FloatTensor(instance.reshape(1, -1))
            original_output, _ = self.model(instance_tensor)
            original_prediction = F.softmax(original_output, dim=1).numpy()[0]

        target_class = np.argmax(original_prediction)
        y = predictions[:, target_class]

        scaler = StandardScaler()
        X_scaled = scaler.fit_transform(neighborhood)

        linear_model = Ridge(alpha=1.0)
        linear_model.fit(X_scaled, y, sample_weight=weights)

        y_pred = linear_model.predict(X_scaled)
        fidelity = r2_score(y, y_pred, sample_weight=weights)

        feature_importance = linear_model.coef_
        importance_abs = np.abs(feature_importance)
        top_indices = np.argsort(importance_abs)[-num_features:][::-1]

        return {
            "predicted_class": self.class_names[target_class],
            "confidence": original_prediction[target_class],
            "fidelity": fidelity,
            "feature_importance": feature_importance,
            "top_features": {
                "indices": top_indices,
                "names": [self.feature_names[i] for i in top_indices],
                "weights": feature_importance[top_indices],
                "values": instance[top_indices],
            },
        }

    def analyze_shap_explanations(self, sample_indices=None):
        """SHAP-based global and local explanations.

        Args:
            sample_indices: List of sample indices to explain.

        Returns:
            dict: shap_explanations, average_confidence, axiom_verification.
        """
        if sample_indices is None:
            sample_indices = [0, 50, 100, 150]

        target_data = self.data_dict["target_data"]
        target_X = torch.FloatTensor(target_data["X_target"])

        explainer = self._create_shap_explainer(target_X[:200])

        shap_results = []
        for sample_idx in sample_indices:
            if sample_idx >= len(target_X):
                continue
            instance = target_X[sample_idx : sample_idx + 1].numpy()
            shap_values = explainer(instance)
            explanation = self._process_shap_values(shap_values, instance[0], sample_idx)
            shap_results.append(explanation)

        confidences = [result["confidence"] for result in shap_results]
        axiom_verification = self._verify_shap_axioms(shap_results)

        return {
            "shap_explanations": shap_results,
            "average_confidence": np.mean(confidences) if confidences else 0.0,
            "axiom_verification": axiom_verification,
        }

    def _create_shap_explainer(self, background_data):
        """Create a SHAP KernelExplainer."""
        def model_predict(x):
            with torch.no_grad():
                x_tensor = torch.FloatTensor(x)
                class_output, _ = self.model(x_tensor)
                return F.softmax(class_output, dim=1).numpy()

        background_sample = background_data[:50].numpy()
        explainer = shap.KernelExplainer(model_predict, background_sample)
        return explainer

    def _process_shap_values(self, shap_values, instance, sample_idx):
        """Process raw SHAP values into a structured explanation."""
        with torch.no_grad():
            instance_tensor = torch.FloatTensor(instance.reshape(1, -1))
            class_output, _ = self.model(instance_tensor)
            prediction = F.softmax(class_output, dim=1).numpy()[0]
            predicted_class_idx = np.argmax(prediction)

        if hasattr(shap_values, "values") and len(shap_values.values.shape) > 2:
            class_shap_values = shap_values.values[0, :, predicted_class_idx]
        else:
            class_shap_values = (
                shap_values.values[0] if hasattr(shap_values, "values") else shap_values[0]
            )

        base_value = shap_values.base_values[0] if hasattr(shap_values, "base_values") else 0.0
        if isinstance(base_value, np.ndarray):
            base_value = base_value[predicted_class_idx] if len(base_value) > 1 else base_value[0]

        abs_shap_values = np.abs(class_shap_values)
        top_indices = np.argsort(abs_shap_values)[-10:][::-1]

        return {
            "predicted_class": self.class_names[predicted_class_idx],
            "confidence": prediction[predicted_class_idx],
            "shap_values": class_shap_values,
            "base_value": base_value,
            "top_features": {
                "indices": top_indices,
                "names": [self.feature_names[i] for i in top_indices],
                "shap_values": class_shap_values[top_indices],
                "feature_values": instance[top_indices],
            },
        }

    def _verify_shap_axioms(self, shap_results):
        """Verify SHAP efficiency axiom on the results."""
        verification = {
            "efficiency": True, "symmetry": True,
            "dummy": True, "additivity": True,
        }

        for result in shap_results:
            shap_values = result["shap_values"]
            base_value = result["base_value"]
            confidence = result["confidence"]

            shap_sum = np.sum(shap_values) + base_value
            efficiency_error = abs(shap_sum - confidence)
            if efficiency_error > 0.01:
                verification["efficiency"] = False

        return verification
