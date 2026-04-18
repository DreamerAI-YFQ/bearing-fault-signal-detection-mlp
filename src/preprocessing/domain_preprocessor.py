"""Domain data preprocessing for source and target domains.

Handles loading, feature alignment, standardization, and train/val/test splitting
for cross-domain bearing fault diagnosis.
"""

import pandas as pd
import numpy as np
from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.model_selection import train_test_split
import pickle
import warnings

from config import TEST_SIZE, VAL_SIZE

warnings.filterwarnings("ignore")


class DomainDataPreprocessor:
    """Preprocess source and target domain data for transfer learning."""

    def __init__(self):
        self.scaler = StandardScaler()
        self.label_encoder = LabelEncoder()
        self.feature_columns = None
        self.source_data = None
        self.target_data = None

    def load_data(self, source_path, target_path):
        """Load source domain CSV and target domain Excel files.

        Args:
            source_path: Path to source domain CSV (with 'label' column).
            target_path: Path to target domain Excel file (unlabeled).
        """
        self.source_data = pd.read_csv(source_path)
        self.target_data = pd.read_excel(target_path)

    def identify_common_features(self):
        """Find feature columns shared between source and target domains.

        Returns:
            list: Sorted list of common feature column names.
        """
        source_features = set(self.source_data.columns) - {"label"}
        target_features = set(self.target_data.columns)
        common_features = list(source_features.intersection(target_features))
        self.feature_columns = sorted(common_features)
        return self.feature_columns

    def preprocess_source_domain(self, test_size=TEST_SIZE, val_size=VAL_SIZE):
        """Split and standardize source domain data.

        Args:
            test_size: Fraction of data for the test set.
            val_size: Fraction of remaining data for the validation set.

        Returns:
            dict: Arrays X_train, X_val, X_test, y_train, y_val, y_test.
        """
        X = self.source_data[self.feature_columns].values
        y = self.source_data["label"].values
        y_encoded = self.label_encoder.fit_transform(y)

        X_temp, X_test, y_temp, y_test = train_test_split(
            X, y_encoded, test_size=test_size, random_state=42, stratify=y_encoded
        )

        val_size_adjusted = val_size / (1 - test_size)
        X_train, X_val, y_train, y_val = train_test_split(
            X_temp, y_temp, test_size=val_size_adjusted, random_state=42, stratify=y_temp
        )

        X_train_scaled = self.scaler.fit_transform(X_train)
        X_val_scaled = self.scaler.transform(X_val)
        X_test_scaled = self.scaler.transform(X_test)

        return {
            "X_train": X_train_scaled,
            "X_val": X_val_scaled,
            "X_test": X_test_scaled,
            "y_train": y_train,
            "y_val": y_val,
            "y_test": y_test,
        }

    def preprocess_target_domain(self):
        """Standardize target domain data using the source-domain scaler.

        Returns:
            dict: Arrays X_target and sample_ids (if available).
        """
        X_target = self.target_data[self.feature_columns].values
        X_target_scaled = self.scaler.transform(X_target)

        return {
            "X_target": X_target_scaled,
            "sample_ids": self.target_data.get("sample_id", range(len(X_target))),
        }

    def save_preprocessed_data(self, source_data, target_data, save_path):
        """Save preprocessed data, scaler, and encoder to a pickle file.

        Args:
            source_data: Output of preprocess_source_domain().
            target_data: Output of preprocess_target_domain().
            save_path: Path to the output .pkl file.
        """
        data_dict = {
            "source_data": source_data,
            "target_data": target_data,
            "feature_columns": self.feature_columns,
            "label_encoder": self.label_encoder,
            "scaler": self.scaler,
        }
        with open(save_path, "wb") as f:
            pickle.dump(data_dict, f)

    @staticmethod
    def load_preprocessed_data(file_path):
        """Load preprocessed data from a pickle file.

        Args:
            file_path: Path to the .pkl file.

        Returns:
            dict: The saved data dictionary.
        """
        with open(file_path, "rb") as f:
            return pickle.load(f)
