"""
Model utilities for ResNet-50 with custom head
Handles model building, loading, and checkpoint management
"""

import torch
import torch.nn as nn
import torchvision.models as models
from pathlib import Path
from typing import Optional, Dict, Tuple
import json


def build_model(
    num_classes: int = 8,
    dropout_head: float = 0.4,
    dropout_classifier: float = 0.3,
    freeze_backbone: bool = True,
    device: str = "cpu",
) -> nn.Module:
    """
    Build ResNet-50 with custom classification head

    Args:
        num_classes: Number of output classes
        dropout_head: Dropout rate for first head layer
        dropout_classifier: Dropout rate for classifier layer
        freeze_backbone: Whether to freeze backbone initially
        device: Device to load model on

    Returns:
        ResNet-50 model with custom head
    """
    # Load pretrained ResNet-50
    model = models.resnet50(weights=models.ResNet50_Weights.IMAGENET1K_V2)

    # Get number of features from ResNet backbone
    num_features = model.fc.in_features

    # Remove original classification head
    model.fc = nn.Identity()

    # Add custom classification head
    custom_head = nn.Sequential(
        nn.Dropout(p=dropout_head),
        nn.Linear(num_features, 512),
        nn.ReLU(inplace=True),
        nn.Dropout(p=dropout_classifier),
        nn.Linear(512, num_classes),
    )

    # Replace with custom head
    model.fc = custom_head

    # Freeze backbone if requested
    if freeze_backbone:
        for param in model.parameters():
            param.requires_grad = False
        # Unfreeze only the custom head
        for param in model.fc.parameters():
            param.requires_grad = True

    # Move to device
    model = model.to(device)

    return model


def unfreeze_backbone(model: nn.Module, optimizer, backbone_lr: float = 1e-4):
    """
    Unfreeze ResNet backbone for fine-tuning
    Updates optimizer to use differential learning rates

    Args:
        model: ResNet model
        optimizer: Optimizer instance
        backbone_lr: Learning rate for backbone layers

    Returns:
        Updated optimizer with new parameter groups
    """
    # Unfreeze backbone
    for param in model.parameters():
        param.requires_grad = True

    # Create new optimizer with differential learning rates
    # Different LR for backbone vs head
    backbone_params = []
    head_params = []

    for name, param in model.named_parameters():
        if "fc" in name:
            head_params.append(param)
        else:
            backbone_params.append(param)

    # Get current head learning rate from optimizer
    head_lr = optimizer.defaults["lr"]

    # Create new parameter groups
    new_optimizer = type(optimizer)(
        [
            {"params": backbone_params, "lr": backbone_lr},
            {"params": head_params, "lr": head_lr},
        ],
        **{k: v for k, v in optimizer.defaults.items() if k != "lr"},
    )

    return new_optimizer


def save_checkpoint(
    model: nn.Module,
    optimizer,
    epoch: int,
    best_acc: float,
    config: Dict,
    checkpoint_path: str,
    train_loss_history: Optional[list] = None,
    val_acc_history: Optional[list] = None,
):
    """
    Save training checkpoint

    Args:
        model: Model to save
        optimizer: Optimizer state
        epoch: Current epoch
        best_acc: Best validation accuracy
        config: Configuration dictionary
        checkpoint_path: Path to save checkpoint
        train_loss_history: Optional training loss history
        val_acc_history: Optional validation accuracy history
    """
    checkpoint = {
        "epoch": epoch,
        "model_state": model.state_dict(),
        "optimizer_state": optimizer.state_dict(),
        "best_acc": best_acc,
        "config": config,
        "train_loss_history": train_loss_history or [],
        "val_acc_history": val_acc_history or [],
    }

    # Create directory if needed
    Path(checkpoint_path).parent.mkdir(parents=True, exist_ok=True)

    # Save checkpoint
    torch.save(checkpoint, checkpoint_path)
    print(f"Checkpoint saved: {checkpoint_path}")


def load_checkpoint(
    checkpoint_path: str, model: nn.Module, optimizer, device: str = "cpu"
) -> Tuple[int, float, list, list]:
    """
    Load training checkpoint

    Args:
        checkpoint_path: Path to checkpoint file
        model: Model to load state into
        optimizer: Optimizer to load state into
        device: Device to load on

    Returns:
        Tuple of (epoch, best_acc, train_loss_history, val_acc_history)
    """
    if not Path(checkpoint_path).exists():
        raise FileNotFoundError(f"Checkpoint not found: {checkpoint_path}")

    checkpoint = torch.load(checkpoint_path, map_location=device)

    # Load model state
    model.load_state_dict(checkpoint["model_state"])

    # Load optimizer state
    optimizer.load_state_dict(checkpoint["optimizer_state"])

    # Extract metadata
    epoch = checkpoint.get("epoch", 0)
    best_acc = checkpoint.get("best_acc", 0.0)
    train_loss_history = checkpoint.get("train_loss_history", [])
    val_acc_history = checkpoint.get("val_acc_history", [])

    print(f"Checkpoint loaded from: {checkpoint_path}")
    print(f"Resuming from epoch {epoch + 1}")

    return epoch, best_acc, train_loss_history, val_acc_history


def load_model(
    checkpoint_path: str, num_classes: int = 8, device: str = "cpu"
) -> nn.Module:
    """
    Load a trained model from checkpoint

    Args:
        checkpoint_path: Path to checkpoint file
        num_classes: Number of classes in model
        device: Device to load on

    Returns:
        Loaded model
    """
    if not Path(checkpoint_path).exists():
        raise FileNotFoundError(f"Model checkpoint not found: {checkpoint_path}")

    # Build model
    model = build_model(num_classes=num_classes, device=device)

    # Load checkpoint
    checkpoint = torch.load(checkpoint_path, map_location=device)
    model.load_state_dict(checkpoint["model_state"])

    # Set to eval mode
    model.eval()

    print(f"Model loaded from: {checkpoint_path}")

    return model


def count_parameters(model: nn.Module) -> Tuple[int, int]:
    """
    Count total and trainable parameters in model

    Args:
        model: PyTorch model

    Returns:
        Tuple of (total_params, trainable_params)
    """
    total_params = sum(p.numel() for p in model.parameters())
    trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    return total_params, trainable_params


def get_model_info(model: nn.Module) -> Dict:
    """
    Get model information

    Args:
        model: PyTorch model

    Returns:
        Dictionary with model info
    """
    total_params, trainable_params = count_parameters(model)

    return {
        "total_parameters": total_params,
        "trainable_parameters": trainable_params,
        "model_name": model.__class__.__name__,
    }
