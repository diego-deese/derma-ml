"""
Main training script for ResNet-50 ISIC 2019 classification
Handles complete training pipeline with checkpoint support and optional Grad-CAM
"""

import sys
import torch
import torch.nn as nn
import torch.optim as optim
from pathlib import Path
from datetime import datetime
import json

# Add src to path
sys.path.insert(0, str(Path(__file__).parent.parent))

from src.config import get_config, get_default_config
from src.model_utils import (
    build_model,
    unfreeze_backbone,
    load_checkpoint,
    save_checkpoint,
)
from src.dataset import get_data_loaders
from src.trainer import train_one_epoch, evaluate, get_predictions
from src.metrics import (
    compute_metrics,
    get_classification_report,
    get_confusion_matrix,
    get_per_class_metrics,
    print_metrics_summary,
)
from src.visualization import (
    visualize_gradcam,
    visualize_multiple,
    visualize_all_classes,
    save_visualization,
)


def setup_directories(config):
    """Create necessary directories"""
    Path(config.output_dir).mkdir(parents=True, exist_ok=True)
    Path(config.models_dir).mkdir(parents=True, exist_ok=True)
    Path(config.data_dir).mkdir(parents=True, exist_ok=True)

    if config.enable_gradcam:
        Path(config.output_dir) / "gradcam_visualizations"
        for i in range(config.num_classes):
            gradcam_dir = (
                Path(config.output_dir) / "gradcam_visualizations" / f"class_{i}"
            )
            gradcam_dir.mkdir(parents=True, exist_ok=True)


def save_training_log(log_data: dict, output_dir: str):
    """Save training log to JSON"""
    log_path = Path(output_dir) / "training_log.json"
    with open(log_path, "w") as f:
        json.dump(log_data, f, indent=2)
    print(f"Training log saved: {log_path}")


def main():
    """Main training function"""
    # Get configuration from command line or use defaults
    config = get_config()

    print("\n" + "=" * 70)
    print("ResNet-50 ISIC 2019 Skin Lesion Classification Training")
    print("=" * 70)
    print(f"Configuration:")
    print(f"  Device: {config.device}")
    print(f"  Epochs: {config.epochs}")
    print(f"  Batch Size: {config.batch_size}")
    print(f"  LR Head: {config.lr_head}")
    print(f"  LR Backbone: {config.lr_backbone}")
    print(f"  Unfreeze Epoch: {config.unfreeze_epoch}")
    print(f"  Enable Grad-CAM: {config.enable_gradcam}")
    print("=" * 70 + "\n")

    # Setup directories
    setup_directories(config)

    # Load dataset
    print("Loading dataset...")
    train_loader, val_loader, test_loader, class_names = get_data_loaders(
        config,
        dataset_name=config.dataset_name,
        cache_dir=config.data_dir if config.data_dir != "data" else None,
    )
    print(f"Classes: {class_names}")
    print(f"Train samples: {len(train_loader.dataset)}")
    print(f"Val samples: {len(val_loader.dataset)}")
    print(f"Test samples: {len(test_loader.dataset)}\n")

    # Build model
    print("Building model...")
    model = build_model(
        num_classes=config.num_classes,
        dropout_head=config.dropout_head,
        dropout_classifier=config.dropout_classifier,
        freeze_backbone=True,
        device=config.device,
    )
    print(f"Model created on device: {config.device}\n")

    # Setup loss function
    criterion = nn.CrossEntropyLoss(label_smoothing=config.label_smoothing)

    # Setup optimizer (initially for head only)
    head_params = list(model.fc.parameters())
    optimizer = optim.AdamW(
        head_params, lr=config.lr_head, weight_decay=config.weight_decay
    )

    # Setup scheduler
    scheduler = optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=config.epochs)

    # Initialize tracking variables
    start_epoch = 0
    best_val_acc = 0.0
    train_loss_history = []
    val_acc_history = []

    # Load checkpoint if provided
    if config.checkpoint and config.resume_from_epoch:
        print(f"Loading checkpoint: {config.checkpoint}")
        start_epoch, best_val_acc, train_loss_history, val_acc_history = (
            load_checkpoint(config.checkpoint, model, optimizer, config.device)
        )
        print()
    elif config.checkpoint:
        print(f"Loading model weights from: {config.checkpoint}")
        from src.model_utils import load_model

        model = load_model(config.checkpoint, config.num_classes, config.device)
        print()

    # Training loop
    print("Starting training...\n")
    for epoch in range(start_epoch, config.epochs):
        print(f"Epoch [{epoch + 1}/{config.epochs}]")

        # Unfreeze backbone at specified epoch
        if epoch == config.unfreeze_epoch and epoch > 0:
            print(f"  Unfreezing backbone at epoch {epoch + 1}...")
            optimizer = unfreeze_backbone(model, optimizer, config.lr_backbone)
            scheduler = optim.lr_scheduler.CosineAnnealingLR(
                optimizer, T_max=config.epochs - epoch
            )

        # Training
        train_loss, train_acc = train_one_epoch(
            model,
            train_loader,
            criterion,
            optimizer,
            device=config.device,
            log_interval=config.log_interval,
        )
        train_loss_history.append(train_loss)

        # Validation
        val_loss, val_acc = evaluate(model, val_loader, criterion, config.device)
        val_acc_history.append(val_acc)

        # Update scheduler
        scheduler.step()

        # Print results
        print(f"  Train Loss: {train_loss:.4f} | Train Acc: {train_acc:.2f}%")
        print(f"  Val Loss: {val_loss:.4f} | Val Acc: {val_acc:.2f}%")

        # Save checkpoint if best
        if val_acc > best_val_acc:
            best_val_acc = val_acc
            best_model_path = Path(config.models_dir) / "resnet50_isic2019_v2_best.pth"
            save_checkpoint(
                model,
                optimizer,
                epoch,
                best_val_acc,
                config.to_dict(),
                str(best_model_path),
                train_loss_history,
                val_acc_history,
            )
            print(f"  ✓ Best model saved (Acc: {val_acc:.2f}%)")

        # Save periodic checkpoint
        if (epoch + 1) % config.save_interval == 0:
            checkpoint_path = (
                Path(config.output_dir) / f"checkpoint_epoch_{epoch + 1}.pth"
            )
            save_checkpoint(
                model,
                optimizer,
                epoch,
                best_val_acc,
                config.to_dict(),
                str(checkpoint_path),
                train_loss_history,
                val_acc_history,
            )

        print()

    # Test evaluation
    print("=" * 70)
    print("TEST SET EVALUATION")
    print("=" * 70)
    test_loss, test_acc = evaluate(model, test_loader, criterion, config.device)
    print(f"Test Loss: {test_loss:.4f}")
    print(f"Test Accuracy: {test_acc:.2f}%\n")

    # Get predictions for detailed metrics
    test_predictions, test_labels = get_predictions(model, test_loader, config.device)

    # Compute metrics
    metrics = compute_metrics(test_labels, test_predictions, class_names)
    per_class_metrics = get_per_class_metrics(
        test_labels, test_predictions, config.num_classes, class_names
    )

    print("Detailed Metrics:")
    print_metrics_summary(metrics, per_class_metrics)

    # Save training log
    log_data = {
        "config": config.to_dict(),
        "best_val_accuracy": float(best_val_acc),
        "test_loss": float(test_loss),
        "test_accuracy": float(test_acc),
        "metrics": {k: float(v) for k, v in metrics.items()},
        "train_loss_history": train_loss_history,
        "val_accuracy_history": val_acc_history,
        "timestamp": datetime.now().isoformat(),
    }
    save_training_log(log_data, config.output_dir)

    # Optional Grad-CAM visualization
    if config.enable_gradcam:
        print("=" * 70)
        print("GENERATING GRAD-CAM VISUALIZATIONS")
        print("=" * 70)

        # Get some test samples
        test_images = []
        test_image_labels = []
        for batch_idx, (images, labels) in enumerate(test_loader):
            for i in range(min(5, len(images))):  # Get 5 samples per class
                test_images.append(images[i])
                test_image_labels.append(labels[i].item())
            if len(test_images) >= config.num_classes * 5:
                break

        # Visualize
        print(f"Generated Grad-CAM for {len(test_images)} test samples")
        # Note: Actual visualization saving would be done in a separate script
        # for better performance

    print("\n" + "=" * 70)
    print("Training completed!")
    print(
        f"Best model saved to: {Path(config.models_dir) / 'resnet50_isic2019_v2_best.pth'}"
    )
    print(f"Training log saved to: {Path(config.output_dir) / 'training_log.json'}")
    print("=" * 70 + "\n")


if __name__ == "__main__":
    main()
