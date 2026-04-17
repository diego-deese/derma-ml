"""
Configuration module for ResNet-50 ISIC 2019 training
Centralizes all hyperparameters and supports CLI argument parsing
"""

import argparse
from pathlib import Path
from dataclasses import dataclass, asdict
from typing import Optional


@dataclass
class Config:
    """Training configuration"""

    # Training parameters
    epochs: int = 20
    batch_size: int = 32
    lr_head: float = 1e-3
    lr_backbone: float = 1e-4
    weight_decay: float = 1e-4
    label_smoothing: float = 0.1
    unfreeze_epoch: int = 3

    # Model parameters
    num_classes: int = 8
    image_size: int = 224
    dropout_head: float = 0.4
    dropout_classifier: float = 0.3

    # Data parameters
    dataset_name: str = "Atoany/ISIC2019"
    train_split: float = 0.8
    val_split: float = 0.1

    # Device and paths
    device: str = "cpu"
    output_dir: str = "outputs"
    models_dir: str = "models"
    data_dir: str = "data"

    # Checkpoint and resume
    checkpoint: Optional[str] = None
    resume_from_epoch: bool = False

    # Grad-CAM visualization
    enable_gradcam: bool = False
    gradcam_layer: str = "layer4"
    gradcam_interval: int = 5

    # Logging
    log_interval: int = 10
    save_interval: int = 5

    def to_dict(self) -> dict:
        """Convert config to dictionary"""
        return asdict(self)

    def to_args_string(self) -> str:
        """Convert config to command line arguments string"""
        args = []
        for key, value in self.to_dict().items():
            if value is not None and value is not False:
                if isinstance(value, bool):
                    if value:
                        args.append(f"--{key.replace('_', '-')}")
                else:
                    args.append(f"--{key.replace('_', '-')} {value}")
        return " ".join(args)


def parse_args() -> Config:
    """Parse command line arguments and return Config object"""
    parser = argparse.ArgumentParser(
        description="ResNet-50 ISIC 2019 Skin Lesion Classification Training",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )

    # Training parameters
    parser.add_argument(
        "--epochs", type=int, default=20, help="Number of training epochs"
    )
    parser.add_argument(
        "--batch-size", type=int, default=32, help="Batch size for training"
    )
    parser.add_argument(
        "--lr-head",
        type=float,
        default=1e-3,
        help="Learning rate for classification head",
    )
    parser.add_argument(
        "--lr-backbone",
        type=float,
        default=1e-4,
        help="Learning rate for ResNet backbone",
    )
    parser.add_argument(
        "--weight-decay",
        type=float,
        default=1e-4,
        help="L2 regularization weight decay",
    )
    parser.add_argument(
        "--label-smoothing",
        type=float,
        default=0.1,
        help="Label smoothing factor for loss function",
    )
    parser.add_argument(
        "--unfreeze-epoch",
        type=int,
        default=3,
        help="Epoch to start unfreezing backbone layers",
    )

    # Model parameters
    parser.add_argument(
        "--num-classes", type=int, default=8, help="Number of classification classes"
    )
    parser.add_argument(
        "--image-size", type=int, default=224, help="Input image size (square)"
    )
    parser.add_argument(
        "--dropout-head",
        type=float,
        default=0.4,
        help="Dropout rate in first head layer",
    )
    parser.add_argument(
        "--dropout-classifier",
        type=float,
        default=0.3,
        help="Dropout rate in second head layer",
    )

    # Data parameters
    parser.add_argument(
        "--dataset-name",
        type=str,
        default="Atoany/ISIC2019",
        help="HuggingFace dataset name",
    )
    parser.add_argument(
        "--train-split", type=float, default=0.8, help="Training data split ratio"
    )
    parser.add_argument(
        "--val-split", type=float, default=0.1, help="Validation data split ratio"
    )

    # Paths
    parser.add_argument(
        "--output-dir",
        type=str,
        default="outputs",
        help="Directory to save outputs and checkpoints",
    )
    parser.add_argument(
        "--models-dir",
        type=str,
        default="models",
        help="Directory to save final models",
    )
    parser.add_argument(
        "--data-dir", type=str, default="data", help="Directory for cached datasets"
    )

    # Device
    parser.add_argument(
        "--device",
        type=str,
        default="cpu",
        choices=["cpu", "cuda"],
        help="Device to use for training",
    )

    # Checkpoint and resume
    parser.add_argument(
        "--checkpoint", type=str, default=None, help="Path to checkpoint to resume from"
    )
    parser.add_argument(
        "--resume-from-epoch",
        action="store_true",
        help="Resume training from checkpoint epoch",
    )

    # Grad-CAM
    parser.add_argument(
        "--enable-gradcam",
        action="store_true",
        help="Enable Grad-CAM visualization during training",
    )
    parser.add_argument(
        "--gradcam-layer",
        type=str,
        default="layer4",
        help="Layer for Grad-CAM visualization",
    )
    parser.add_argument(
        "--gradcam-interval",
        type=int,
        default=5,
        help="Interval (epochs) for Grad-CAM visualization",
    )

    # Logging
    parser.add_argument(
        "--log-interval",
        type=int,
        default=10,
        help="Interval for logging training progress",
    )
    parser.add_argument(
        "--save-interval",
        type=int,
        default=5,
        help="Interval (epochs) for saving checkpoints",
    )

    args = parser.parse_args()

    # Convert to Config object
    config = Config(
        epochs=args.epochs,
        batch_size=args.batch_size,
        lr_head=args.lr_head,
        lr_backbone=args.lr_backbone,
        weight_decay=args.weight_decay,
        label_smoothing=args.label_smoothing,
        unfreeze_epoch=args.unfreeze_epoch,
        num_classes=args.num_classes,
        image_size=args.image_size,
        dropout_head=args.dropout_head,
        dropout_classifier=args.dropout_classifier,
        dataset_name=args.dataset_name,
        train_split=args.train_split,
        val_split=args.val_split,
        device=args.device,
        output_dir=args.output_dir,
        models_dir=args.models_dir,
        data_dir=args.data_dir,
        checkpoint=args.checkpoint,
        resume_from_epoch=args.resume_from_epoch,
        enable_gradcam=args.enable_gradcam,
        gradcam_layer=args.gradcam_layer,
        gradcam_interval=args.gradcam_interval,
        log_interval=args.log_interval,
        save_interval=args.save_interval,
    )

    return config


def get_config(args: Optional[list] = None) -> Config:
    """
    Get configuration from command line arguments

    Args:
        args: Optional list of command line arguments. If None, uses sys.argv

    Returns:
        Config object with parsed parameters
    """
    import sys

    # Save original sys.argv
    original_argv = sys.argv.copy()

    try:
        if args is not None:
            sys.argv = [sys.argv[0]] + args

        config = parse_args()
    finally:
        # Restore original sys.argv
        sys.argv = original_argv

    return config


def get_default_config() -> Config:
    """Get default configuration without parsing arguments"""
    return Config()
