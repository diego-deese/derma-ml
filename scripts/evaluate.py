"""
Evaluation script for testing trained models
Loads a checkpoint and evaluates on test set with detailed metrics
"""

import sys
import torch
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))

from src.config import get_default_config
from src.model_utils import load_model
from src.dataset import get_data_loaders
from src.trainer import evaluate, get_predictions
from src.metrics import (
    compute_metrics,
    get_classification_report,
    get_confusion_matrix,
    get_per_class_metrics,
    print_metrics_summary,
)
import argparse


def main():
    """Main evaluation function"""
    parser = argparse.ArgumentParser(
        description="Evaluate trained ResNet-50 model on test set"
    )
    parser.add_argument(
        "--checkpoint", type=str, required=True, help="Path to model checkpoint"
    )
    parser.add_argument(
        "--device",
        type=str,
        default="cpu",
        choices=["cpu", "cuda"],
        help="Device to run evaluation on",
    )
    parser.add_argument(
        "--batch-size", type=int, default=32, help="Batch size for evaluation"
    )
    parser.add_argument(
        "--output-dir", type=str, default="outputs", help="Output directory for results"
    )

    args = parser.parse_args()

    # Setup config
    config = get_default_config()
    config.device = args.device
    config.batch_size = args.batch_size
    config.output_dir = args.output_dir

    print("\n" + "=" * 70)
    print("Model Evaluation")
    print("=" * 70)
    print(f"Checkpoint: {args.checkpoint}")
    print(f"Device: {args.device}")
    print("=" * 70 + "\n")

    # Load data
    print("Loading dataset...")
    _, _, test_loader, class_names = get_data_loaders(config)
    print(f"Classes: {class_names}")
    print(f"Test samples: {len(test_loader.dataset)}\n")

    # Load model
    print("Loading model...")
    model = load_model(args.checkpoint, len(class_names), args.device)
    print()

    # Evaluate
    print("Evaluating on test set...")
    criterion = torch.nn.CrossEntropyLoss()
    test_loss, test_acc = evaluate(model, test_loader, criterion, args.device)
    print(f"Test Loss: {test_loss:.4f}")
    print(f"Test Accuracy: {test_acc:.2f}%\n")

    # Get predictions
    print("Computing detailed metrics...")
    test_predictions, test_labels = get_predictions(model, test_loader, args.device)

    # Compute metrics
    metrics = compute_metrics(test_labels, test_predictions, class_names)
    per_class_metrics = get_per_class_metrics(
        test_labels, test_predictions, len(class_names), class_names
    )

    print_metrics_summary(metrics, per_class_metrics)

    # Classification report
    print("Classification Report:")
    print(get_classification_report(test_labels, test_predictions, class_names))

    # Confusion matrix
    print("\nConfusion Matrix:")
    cm = get_confusion_matrix(test_labels, test_predictions, len(class_names))
    print(cm)


if __name__ == "__main__":
    main()
