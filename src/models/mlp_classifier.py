"""MLP classifier for bearing fault diagnosis."""

import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader, TensorDataset
import torch.nn.functional as F
import numpy as np

from config import (
    MLP_HIDDEN_DIMS, MLP_DROPOUT_RATE, NUM_CLASSES,
    MLP_LEARNING_RATE, MLP_WEIGHT_DECAY, MLP_PATIENCE,
)


class MLPClassifier(nn.Module):
    """Multi-Layer Perceptron with BatchNorm and Dropout."""

    def __init__(self, input_dim, hidden_dims=None, num_classes=NUM_CLASSES,
                 dropout_rate=MLP_DROPOUT_RATE):
        super(MLPClassifier, self).__init__()

        if hidden_dims is None:
            hidden_dims = MLP_HIDDEN_DIMS

        layers = []
        prev_dim = input_dim
        for hidden_dim in hidden_dims:
            layers.append(nn.Linear(prev_dim, hidden_dim))
            layers.append(nn.BatchNorm1d(hidden_dim))
            layers.append(nn.ReLU())
            layers.append(nn.Dropout(dropout_rate))
            prev_dim = hidden_dim
        layers.append(nn.Linear(prev_dim, num_classes))
        self.network = nn.Sequential(*layers)

    def forward(self, x):
        return self.network(x)


class BearingMLPClassifier:
    """Wrapper class for training and evaluating the MLP classifier."""

    def __init__(self, input_dim=None, hidden_dims=None, num_classes=NUM_CLASSES,
                 dropout_rate=MLP_DROPOUT_RATE, lr=MLP_LEARNING_RATE,
                 weight_decay=MLP_WEIGHT_DECAY, patience=MLP_PATIENCE):
        from sklearn.preprocessing import StandardScaler, LabelEncoder

        self.model = None
        self.scaler = StandardScaler()
        self.label_encoder = LabelEncoder()
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.training_history = {
            "train_loss": [], "val_loss": [],
            "train_acc": [], "val_acc": [],
        }
        self.input_dim = input_dim
        self.hidden_dims = hidden_dims
        self.num_classes = num_classes
        self.dropout_rate = dropout_rate
        self.lr = lr
        self.weight_decay = weight_decay
        self.patience = patience

    def load_and_preprocess_data(self, file_path, test_size=0.15, val_size=0.176):
        """Load CSV data and split into train/val/test sets.

        Args:
            file_path: Path to balanced bearing dataset CSV.
            test_size: Fraction for test set.
            val_size: Fraction of remaining for validation set.

        Returns:
            tuple: (X_train, X_val, X_test, y_train, y_val, y_test, feature_columns)
        """
        from sklearn.model_selection import train_test_split
        import pandas as pd

        df = pd.read_csv(file_path)
        feature_columns = [col for col in df.columns if col != "label"]
        X = df[feature_columns].values
        y = df["label"].values

        X = self.scaler.fit_transform(X)
        y = self.label_encoder.fit_transform(y)

        X_temp, X_test, y_temp, y_test = train_test_split(
            X, y, test_size=test_size, random_state=42, stratify=y
        )
        X_train, X_val, y_train, y_val = train_test_split(
            X_temp, y_temp, test_size=val_size, random_state=42, stratify=y_temp
        )

        self.input_dim = X_train.shape[1]
        return X_train, X_val, X_test, y_train, y_val, y_test, feature_columns

    def build_model(self, input_dim=None):
        """Instantiate the MLP model.

        Args:
            input_dim: Number of input features. If None, uses self.input_dim.

        Returns:
            MLPClassifier: The built model.
        """
        if input_dim is None:
            input_dim = self.input_dim
        self.model = MLPClassifier(
            input_dim, self.hidden_dims, self.num_classes, self.dropout_rate
        )
        self.model.to(self.device)
        return self.model

    def train_model(self, X_train, X_val, y_train, y_val,
                    epochs=100, batch_size=32, lr=None,
                    checkpoint_path=None):
        """Train the MLP model with early stopping.

        Args:
            X_train, X_val: Feature arrays.
            y_train, y_val: Label arrays.
            epochs: Maximum training epochs.
            batch_size: Mini-batch size.
            lr: Learning rate (defaults to self.lr).
            checkpoint_path: Path to save best model weights.
        """
        from config import CHECKPOINT_DIR

        if lr is None:
            lr = self.lr
        if checkpoint_path is None:
            checkpoint_path = str(CHECKPOINT_DIR / "best_mlp_model.pth")

        train_dataset = TensorDataset(
            torch.FloatTensor(X_train), torch.LongTensor(y_train)
        )
        val_dataset = TensorDataset(
            torch.FloatTensor(X_val), torch.LongTensor(y_val)
        )
        train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True)
        val_loader = DataLoader(val_dataset, batch_size=batch_size, shuffle=False)

        criterion = nn.CrossEntropyLoss()
        optimizer = optim.Adam(
            self.model.parameters(), lr=lr, weight_decay=self.weight_decay
        )
        scheduler = optim.lr_scheduler.ReduceLROnPlateau(
            optimizer, mode="min", factor=0.5, patience=10
        )

        best_val_loss = float("inf")
        patience_counter = 0

        for epoch in range(epochs):
            # Training
            self.model.train()
            train_loss = 0.0
            train_correct = 0
            train_total = 0

            for batch_X, batch_y in train_loader:
                batch_X, batch_y = batch_X.to(self.device), batch_y.to(self.device)
                optimizer.zero_grad()
                outputs = self.model(batch_X)
                loss = criterion(outputs, batch_y)
                loss.backward()
                optimizer.step()

                train_loss += loss.item()
                _, predicted = torch.max(outputs.data, 1)
                train_total += batch_y.size(0)
                train_correct += (predicted == batch_y).sum().item()

            # Validation
            self.model.eval()
            val_loss = 0.0
            val_correct = 0
            val_total = 0

            with torch.no_grad():
                for batch_X, batch_y in val_loader:
                    batch_X, batch_y = batch_X.to(self.device), batch_y.to(self.device)
                    outputs = self.model(batch_X)
                    loss = criterion(outputs, batch_y)
                    val_loss += loss.item()
                    _, predicted = torch.max(outputs.data, 1)
                    val_total += batch_y.size(0)
                    val_correct += (predicted == batch_y).sum().item()

            train_loss /= len(train_loader)
            val_loss /= len(val_loader)
            train_acc = train_correct / train_total
            val_acc = val_correct / val_total

            self.training_history["train_loss"].append(train_loss)
            self.training_history["val_loss"].append(val_loss)
            self.training_history["train_acc"].append(train_acc)
            self.training_history["val_acc"].append(val_acc)

            scheduler.step(val_loss)

            if val_loss < best_val_loss:
                best_val_loss = val_loss
                patience_counter = 0
                torch.save(self.model.state_dict(), checkpoint_path)
            else:
                patience_counter += 1

            if patience_counter >= self.patience:
                print(f"Early stopping at epoch {epoch + 1}")
                break

        self.model.load_state_dict(torch.load(checkpoint_path, map_location=self.device))

    def evaluate_model(self, X_test, y_test, batch_size=32):
        """Evaluate the model on test data.

        Args:
            X_test: Test feature array.
            y_test: Test label array.
            batch_size: Batch size for inference.

        Returns:
            dict: accuracy, predictions, probabilities, true_labels, class_names.
        """
        from sklearn.metrics import classification_report, accuracy_score

        self.model.eval()
        test_dataset = TensorDataset(
            torch.FloatTensor(X_test), torch.LongTensor(y_test)
        )
        test_loader = DataLoader(test_dataset, batch_size=batch_size, shuffle=False)

        all_predictions = []
        all_probabilities = []
        all_labels = []

        with torch.no_grad():
            for batch_X, batch_y in test_loader:
                batch_X = batch_X.to(self.device)
                outputs = self.model(batch_X)
                probabilities = F.softmax(outputs, dim=1)
                _, predicted = torch.max(outputs, 1)
                all_predictions.extend(predicted.cpu().numpy())
                all_probabilities.extend(probabilities.cpu().numpy())
                all_labels.extend(batch_y.numpy())

        accuracy = accuracy_score(all_labels, all_predictions)
        class_names = self.label_encoder.classes_

        print(f"Test Accuracy: {accuracy:.4f}")
        print("\nClassification Report:")
        print(classification_report(all_labels, all_predictions, target_names=class_names))

        return {
            "accuracy": accuracy,
            "predictions": all_predictions,
            "probabilities": all_probabilities,
            "true_labels": all_labels,
            "class_names": class_names,
        }
