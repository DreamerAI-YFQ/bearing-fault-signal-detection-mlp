"""Trainer for the DANN domain-adversarial transfer learning model."""

import torch
import torch.nn as nn
import torch.optim as optim
import torch.nn.functional as F
from torch.utils.data import DataLoader, TensorDataset
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pickle

from config import (
    NUM_CLASSES, DANN_EPOCHS, DANN_BATCH_SIZE, DANN_LEARNING_RATE,
    DANN_WEIGHT_DECAY, DANN_PATIENCE, CHECKPOINT_DIR, OUTPUT_DIR,
)
from src.models.dann_model import DANNModel


class DANNTrainer:
    """High-level trainer for the DANN transfer learning model."""

    def __init__(self, input_dim, num_classes=NUM_CLASSES, device="cuda"):
        self.device = torch.device(device if torch.cuda.is_available() else "cpu")
        self.model = DANNModel(input_dim, num_classes).to(self.device)
        self.num_classes = num_classes
        self.class_criterion = nn.CrossEntropyLoss()
        self.domain_criterion = nn.CrossEntropyLoss()
        self.train_history = {
            "class_loss": [], "domain_loss": [], "total_loss": [],
            "source_acc": [], "target_acc": [], "domain_acc": [],
        }

    def prepare_data(self, source_data, target_data, batch_size=DANN_BATCH_SIZE):
        """Create DataLoaders for source, target, and validation data.

        Args:
            source_data: dict with X_train, X_val, y_train, y_val arrays.
            target_data: dict with X_target array.
            batch_size: Batch size for DataLoaders.

        Returns:
            tuple: (source_loader, target_loader, val_loader)
        """
        X_source_train = torch.FloatTensor(source_data["X_train"])
        y_source_train = torch.LongTensor(source_data["y_train"])
        X_source_val = torch.FloatTensor(source_data["X_val"])
        y_source_val = torch.LongTensor(source_data["y_val"])
        X_target = torch.FloatTensor(target_data["X_target"])

        domain_labels_source = torch.zeros(X_source_train.size(0), dtype=torch.long)
        domain_labels_target = torch.ones(X_target.size(0), dtype=torch.long)

        source_dataset = TensorDataset(X_source_train, y_source_train, domain_labels_source)
        target_dataset = TensorDataset(
            X_target, torch.zeros(X_target.size(0), dtype=torch.long), domain_labels_target
        )
        val_dataset = TensorDataset(
            X_source_val, y_source_val, torch.zeros(X_source_val.size(0), dtype=torch.long)
        )

        source_loader = DataLoader(source_dataset, batch_size=batch_size, shuffle=True)
        target_loader = DataLoader(target_dataset, batch_size=batch_size, shuffle=True)
        val_loader = DataLoader(val_dataset, batch_size=batch_size, shuffle=False)

        return source_loader, target_loader, val_loader

    def train(self, source_data, target_data, epochs=DANN_EPOCHS,
              lr=DANN_LEARNING_RATE, batch_size=DANN_BATCH_SIZE,
              checkpoint_path=None):
        """Train the DANN model with domain-adversarial loss.

        Args:
            source_data: Source domain data dict.
            target_data: Target domain data dict.
            epochs: Max training epochs.
            lr: Learning rate.
            batch_size: Batch size.
            checkpoint_path: Path to save best model.

        Returns:
            DANNModel: The trained model (loaded with best weights).
        """
        if checkpoint_path is None:
            checkpoint_path = str(CHECKPOINT_DIR / "best_dann_model.pth")

        print("=" * 80)
        print("Starting Domain-Adversarial Transfer Learning Training")
        print("=" * 80)

        source_loader, target_loader, val_loader = self.prepare_data(
            source_data, target_data, batch_size
        )

        optimizer = optim.Adam(self.model.parameters(), lr=lr, weight_decay=DANN_WEIGHT_DECAY)
        scheduler = optim.lr_scheduler.ReduceLROnPlateau(
            optimizer, mode="min", factor=0.5, patience=10
        )

        print(f"Training configuration:")
        print(f"  Epochs: {epochs}")
        print(f"  Learning rate: {lr}")
        print(f"  Batch size: {batch_size}")
        print(f"  Device: {self.device}")

        best_val_acc = 0.0
        patience_counter = 0

        for epoch in range(epochs):
            # Lambda schedule: 0 -> 1 over training
            p = float(epoch) / epochs
            lambda_p = 2.0 / (1.0 + np.exp(-10 * p)) - 1

            self.model.train()
            epoch_class_loss = 0.0
            epoch_domain_loss = 0.0
            epoch_total_loss = 0.0
            source_correct = 0
            source_total = 0
            domain_correct = 0
            domain_total = 0

            target_iter = iter(target_loader)

            for batch_idx, (source_x, source_y, source_domain) in enumerate(source_loader):
                try:
                    target_x, _, target_domain = next(target_iter)
                except StopIteration:
                    target_iter = iter(target_loader)
                    target_x, _, target_domain = next(target_iter)

                source_x = source_x.to(self.device)
                source_y = source_y.to(self.device)
                source_domain = source_domain.to(self.device)
                target_x = target_x.to(self.device)
                target_domain = target_domain.to(self.device)

                combined_x = torch.cat([source_x, target_x], dim=0)
                combined_domain = torch.cat([source_domain, target_domain], dim=0)

                optimizer.zero_grad()

                class_output, domain_output = self.model(combined_x, lambda_p)

                source_class_output = class_output[: source_x.size(0)]
                class_loss = self.class_criterion(source_class_output, source_y)
                domain_loss = self.domain_criterion(domain_output, combined_domain)
                total_loss = class_loss + domain_loss

                total_loss.backward()
                optimizer.step()

                epoch_class_loss += class_loss.item()
                epoch_domain_loss += domain_loss.item()
                epoch_total_loss += total_loss.item()

                _, predicted = torch.max(source_class_output.data, 1)
                source_total += source_y.size(0)
                source_correct += (predicted == source_y).sum().item()

                _, predicted_domain = torch.max(domain_output.data, 1)
                domain_total += combined_domain.size(0)
                domain_correct += (predicted_domain == combined_domain).sum().item()

            val_acc = self._evaluate_source_domain(val_loader)

            avg_class_loss = epoch_class_loss / len(source_loader)
            avg_domain_loss = epoch_domain_loss / len(source_loader)
            avg_total_loss = epoch_total_loss / len(source_loader)
            source_acc = 100 * source_correct / source_total
            domain_acc = 100 * domain_correct / domain_total

            self.train_history["class_loss"].append(avg_class_loss)
            self.train_history["domain_loss"].append(avg_domain_loss)
            self.train_history["total_loss"].append(avg_total_loss)
            self.train_history["source_acc"].append(source_acc)
            self.train_history["target_acc"].append(val_acc)
            self.train_history["domain_acc"].append(domain_acc)

            scheduler.step(avg_total_loss)

            if (epoch + 1) % 10 == 0 or epoch == 0:
                print(
                    f"Epoch [{epoch+1}/{epochs}] - "
                    f"Class Loss: {avg_class_loss:.4f}, Domain Loss: {avg_domain_loss:.4f}, "
                    f"Source Acc: {source_acc:.2f}%, Val Acc: {val_acc:.2f}%, "
                    f"Domain Acc: {domain_acc:.2f}%, Lambda: {lambda_p:.3f}"
                )

            if val_acc > best_val_acc:
                best_val_acc = val_acc
                patience_counter = 0
                torch.save(self.model.state_dict(), checkpoint_path)
            else:
                patience_counter += 1

            if patience_counter >= DANN_PATIENCE:
                print(f"\nEarly stopping triggered at epoch {epoch+1}")
                break

        self.model.load_state_dict(
            torch.load(checkpoint_path, map_location=self.device)
        )
        print(f"\nTraining completed, best validation accuracy: {best_val_acc:.2f}%")
        return self.model

    def _evaluate_source_domain(self, val_loader):
        """Evaluate classification accuracy on source domain validation set."""
        self.model.eval()
        correct = 0
        total = 0

        with torch.no_grad():
            for data, target, _ in val_loader:
                data, target = data.to(self.device), target.to(self.device)
                class_output, _ = self.model(data)
                _, predicted = torch.max(class_output.data, 1)
                total += target.size(0)
                correct += (predicted == target).sum().item()

        return 100 * correct / total

    def predict_target_domain(self, target_data, batch_size=64):
        """Predict labels for unlabeled target domain data.

        Args:
            target_data: dict with X_target array.
            batch_size: Batch size for inference.

        Returns:
            dict: predictions, probabilities, features arrays.
        """
        print("\nPredicting Target Domain Labels")
        print("-" * 50)

        self.model.eval()
        X_target = torch.FloatTensor(target_data["X_target"]).to(self.device)

        predictions = []
        probabilities = []
        features_list = []

        with torch.no_grad():
            for i in range(0, X_target.size(0), batch_size):
                batch = X_target[i : i + batch_size]
                class_output, _, features = self.model(batch, return_features=True)

                probs = F.softmax(class_output, dim=1)
                _, preds = torch.max(class_output, 1)

                predictions.extend(preds.cpu().numpy())
                probabilities.extend(probs.cpu().numpy())
                features_list.extend(features.cpu().numpy())

        predictions = np.array(predictions)
        probabilities = np.array(probabilities)
        features_array = np.array(features_list)

        print(f"Predicted {len(predictions)} target samples")

        return {
            "predictions": predictions,
            "probabilities": probabilities,
            "features": features_array,
        }

    def plot_training_history(self, save_path=None):
        """Plot and save training history curves.

        Args:
            save_path: Path to save the figure. Defaults to outputs dir.
        """
        if save_path is None:
            save_path = str(OUTPUT_DIR / "dann_training_history.png")

        fig, axes = plt.subplots(2, 2, figsize=(15, 10))

        axes[0, 0].plot(self.train_history["class_loss"], label="Class Loss", linewidth=2)
        axes[0, 0].plot(self.train_history["domain_loss"], label="Domain Loss", linewidth=2)
        axes[0, 0].plot(self.train_history["total_loss"], label="Total Loss", linewidth=2)
        axes[0, 0].set_title("Training Loss Curves")
        axes[0, 0].set_xlabel("Epoch")
        axes[0, 0].set_ylabel("Loss")
        axes[0, 0].legend()
        axes[0, 0].grid(True, alpha=0.3)

        axes[0, 1].plot(self.train_history["source_acc"], label="Source Accuracy", linewidth=2)
        axes[0, 1].plot(self.train_history["target_acc"], label="Validation Accuracy", linewidth=2)
        axes[0, 1].plot(self.train_history["domain_acc"], label="Domain Accuracy", linewidth=2)
        axes[0, 1].set_title("Training Accuracy Curves")
        axes[0, 1].set_xlabel("Epoch")
        axes[0, 1].set_ylabel("Accuracy (%)")
        axes[0, 1].legend()
        axes[0, 1].grid(True, alpha=0.3)

        axes[1, 0].plot(self.train_history["class_loss"], linewidth=2, color="blue")
        axes[1, 0].set_title("Class Loss Detail")
        axes[1, 0].set_xlabel("Epoch")
        axes[1, 0].set_ylabel("Class Loss")
        axes[1, 0].grid(True, alpha=0.3)

        axes[1, 1].plot(self.train_history["domain_loss"], linewidth=2, color="red")
        axes[1, 1].set_title("Domain Loss Detail")
        axes[1, 1].set_xlabel("Epoch")
        axes[1, 1].set_ylabel("Domain Loss")
        axes[1, 1].grid(True, alpha=0.3)

        plt.tight_layout()
        plt.savefig(save_path, dpi=300, bbox_inches="tight")
        plt.close()
        print(f"Training history plot saved to {save_path}")
