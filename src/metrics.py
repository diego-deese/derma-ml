"""
Metrics computation for classification evaluation
Provides functions for computing classification metrics
"""

import numpy as np
from sklearn.metrics import (
    classification_report,
    confusion_matrix,
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
)
from typing import Dict, List, Tuple


def compute_metrics(
    y_true: List[int],
    y_pred: List[int],
    class_names: List[str],
    average: str = "weighted",
) -> Dict:
    """
    Compute comprehensive classification metrics

    Args:
        y_true: True labels
        y_pred: Predicted labels
        class_names: List of class names
        average: Averaging method for metrics ('weighted', 'macro', 'micro')

    Returns:
        Dictionary with computed metrics
    """
    # Convert to numpy arrays
    y_true = np.array(y_true)
    y_pred = np.array(y_pred)

    metrics = {
        "accuracy": accuracy_score(y_true, y_pred),
        "precision": precision_score(y_true, y_pred, average=average, zero_division=0),
        "recall": recall_score(y_true, y_pred, average=average, zero_division=0),
        "f1": f1_score(y_true, y_pred, average=average, zero_division=0),
    }

    return metrics


def get_classification_report(
    y_true: List[int], y_pred: List[int], class_names: List[str], as_dict: bool = False
) -> str or Dict:
    """
    Generate classification report

    Args:
        y_true: True labels
        y_pred: Predicted labels
        class_names: List of class names
        as_dict: Return as dictionary instead of string

    Returns:
        Classification report (string or dict)
    """
    return classification_report(
        y_true, y_pred, target_names=class_names, output_dict=as_dict, zero_division=0
    )


def get_confusion_matrix(
    y_true: List[int], y_pred: List[int], num_classes: int = None
) -> np.ndarray:
    """
    Compute confusion matrix

    Args:
        y_true: True labels
        y_pred: Predicted labels
        num_classes: Number of classes (optional)

    Returns:
        Confusion matrix as numpy array
    """
    if num_classes is None:
        num_classes = max(max(y_true), max(y_pred)) + 1

    return confusion_matrix(y_true, y_pred, labels=list(range(num_classes)))


def get_per_class_metrics(
    y_true: List[int],
    y_pred: List[int],
    num_classes: int,
    class_names: List[str] = None,
) -> Dict:
    """
    Compute per-class metrics

    Args:
        y_true: True labels
        y_pred: Predicted labels
        num_classes: Number of classes
        class_names: Optional list of class names

    Returns:
        Dictionary with per-class metrics
    """
    if class_names is None:
        class_names = [f"Class {i}" for i in range(num_classes)]

    y_true = np.array(y_true)
    y_pred = np.array(y_pred)

    per_class_metrics = {}

    for class_idx in range(num_classes):
        # Binary classification for this class
        y_true_binary = (y_true == class_idx).astype(int)
        y_pred_binary = (y_pred == class_idx).astype(int)

        per_class_metrics[class_names[class_idx]] = {
            "precision": precision_score(y_true_binary, y_pred_binary, zero_division=0),
            "recall": recall_score(y_true_binary, y_pred_binary, zero_division=0),
            "f1": f1_score(y_true_binary, y_pred_binary, zero_division=0),
            "support": np.sum(y_true_binary),
        }

    return per_class_metrics


def print_metrics_summary(metrics: Dict, per_class_metrics: Dict = None) -> None:
    """
    Print formatted metrics summary

    Args:
        metrics: Overall metrics dictionary
        per_class_metrics: Optional per-class metrics dictionary
    """
    print("\n" + "=" * 60)
    print("OVERALL METRICS")
    print("=" * 60)
    for key, value in metrics.items():
        print(f"{key.upper():15s}: {value:.4f}")

    if per_class_metrics:
        print("\n" + "=" * 60)
        print("PER-CLASS METRICS")
        print("=" * 60)
        for class_name, class_metrics in per_class_metrics.items():
            print(f"\n{class_name}:")
            for key, value in class_metrics.items():
                if key != "support":
                    print(f"  {key:10s}: {value:.4f}")
                else:
                    print(f"  {key:10s}: {int(value)}")
    print("=" * 60 + "\n")
