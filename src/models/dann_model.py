"""Domain-Adversarial Neural Network (DANN) for bearing fault diagnosis.

Implements the DANN architecture with Gradient Reversal Layer for
unsupervised domain adaptation between source and target bearing datasets.
"""

import torch
import torch.nn as nn
from torch.autograd import Function

from config import (
    NUM_CLASSES, DANN_FEATURE_DIMS, DANN_CLASS_HIDDEN,
    DANN_DOMAIN_HIDDEN, DANN_DROPOUT_RATE,
)


class GradientReversalFunction(Function):
    """Gradient reversal operation: identity in forward, negated in backward."""

    @staticmethod
    def forward(ctx, x, lambda_p):
        ctx.lambda_p = lambda_p
        return x.view_as(x)

    @staticmethod
    def backward(ctx, grad_output):
        output = grad_output.neg() * ctx.lambda_p
        return output, None


class GradientReversalLayer(nn.Module):
    """Module wrapper for GradientReversalFunction."""

    def __init__(self):
        super(GradientReversalLayer, self).__init__()

    def forward(self, x, lambda_p=1.0):
        return GradientReversalFunction.apply(x, lambda_p)


class FeatureExtractor(nn.Module):
    """Shared feature extractor network."""

    def __init__(self, input_dim, hidden_dims=None, dropout_rate=DANN_DROPOUT_RATE):
        super(FeatureExtractor, self).__init__()

        if hidden_dims is None:
            hidden_dims = DANN_FEATURE_DIMS

        layers = []
        prev_dim = input_dim
        for hidden_dim in hidden_dims:
            layers.append(nn.Linear(prev_dim, hidden_dim))
            layers.append(nn.BatchNorm1d(hidden_dim))
            layers.append(nn.ReLU())
            layers.append(nn.Dropout(dropout_rate))
            prev_dim = hidden_dim
        self.network = nn.Sequential(*layers)
        self.output_dim = prev_dim

    def forward(self, x):
        return self.network(x)


class ClassClassifier(nn.Module):
    """Fault classification head."""

    def __init__(self, feature_dim, num_classes=NUM_CLASSES,
                 hidden_dim=DANN_CLASS_HIDDEN, dropout_rate=DANN_DROPOUT_RATE):
        super(ClassClassifier, self).__init__()

        self.classifier = nn.Sequential(
            nn.Linear(feature_dim, hidden_dim),
            nn.BatchNorm1d(hidden_dim),
            nn.ReLU(),
            nn.Dropout(dropout_rate),
            nn.Linear(hidden_dim, num_classes),
        )

    def forward(self, x):
        return self.classifier(x)


class DomainClassifier(nn.Module):
    """Domain discrimination head (source vs. target)."""

    def __init__(self, feature_dim, hidden_dim=DANN_DOMAIN_HIDDEN,
                 dropout_rate=DANN_DROPOUT_RATE):
        super(DomainClassifier, self).__init__()

        self.classifier = nn.Sequential(
            nn.Linear(feature_dim, hidden_dim),
            nn.BatchNorm1d(hidden_dim),
            nn.ReLU(),
            nn.Dropout(dropout_rate),
            nn.Linear(hidden_dim, 2),
        )

    def forward(self, x):
        return self.classifier(x)


class DANNModel(nn.Module):
    """Domain-Adversarial Neural Network combining feature extractor,
    class classifier, and domain classifier with gradient reversal."""

    def __init__(self, input_dim, num_classes=NUM_CLASSES,
                 feature_dims=None, class_hidden=DANN_CLASS_HIDDEN,
                 domain_hidden=DANN_DOMAIN_HIDDEN,
                 dropout_rate=DANN_DROPOUT_RATE):
        super(DANNModel, self).__init__()

        self.feature_extractor = FeatureExtractor(
            input_dim, feature_dims, dropout_rate
        )
        self.class_classifier = ClassClassifier(
            self.feature_extractor.output_dim, num_classes, class_hidden, dropout_rate
        )
        self.domain_classifier = DomainClassifier(
            self.feature_extractor.output_dim, domain_hidden, dropout_rate
        )
        self.grl = GradientReversalLayer()

    def forward(self, x, lambda_p=1.0, return_features=False):
        features = self.feature_extractor(x)
        class_output = self.class_classifier(features)
        reversed_features = self.grl(features, lambda_p)
        domain_output = self.domain_classifier(reversed_features)

        if return_features:
            return class_output, domain_output, features
        else:
            return class_output, domain_output
