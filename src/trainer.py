"""
Training and evaluation loops for ResNet-50 ISIC 2019
Handles model training, validation, and metrics computation
"""

import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from tqdm import tqdm
from typing import Tuple, Dict


def train_one_epoch(
    model: nn.Module,
    train_loader: DataLoader,
    criterion: nn.Module,
    optimizer,
    device: str = "cpu",
    log_interval: int = 10,
) -> Tuple[float, float]:
    """
    Train model for one epoch

    Args:
        model: Model to train
        train_loader: Training data loader
        criterion: Loss function
        optimizer: Optimizer
        device: Device to train on
        log_interval: Interval for logging progress

    Returns:
        Tuple of (average_loss, average_accuracy)
    """
    model.train()

    total_loss = 0.0
    correct = 0
    total = 0

    progress_bar = tqdm(train_loader, desc="Training", leave=False)

    for batch_idx, (images, labels) in enumerate(progress_bar):
        # Move to device
        images = images.to(device)
        labels = labels.to(device)

        # Forward pass
        outputs = model(images)
        loss = criterion(outputs, labels)

        # Backward pass
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()

        # Statistics
        total_loss += loss.item()
        _, predicted = torch.max(outputs.data, 1)
        total += labels.size(0)
        correct += (predicted == labels).sum().item()

        # Log progress
        if (batch_idx + 1) % log_interval == 0:
            avg_loss = total_loss / (batch_idx + 1)
            accuracy = 100 * correct / total
            progress_bar.set_postfix(
                {"loss": f"{avg_loss:.4f}", "acc": f"{accuracy:.2f}%"}
            )

    avg_loss = total_loss / len(train_loader)
    avg_accuracy = 100 * correct / total

    return avg_loss, avg_accuracy


def evaluate(
    model: nn.Module, val_loader: DataLoader, criterion: nn.Module, device: str = "cpu"
) -> Tuple[float, float]:
    """
    Evaluate model on validation/test set

    Args:
        model: Model to evaluate
        val_loader: Validation/test data loader
        criterion: Loss function
        device: Device to evaluate on

    Returns:
        Tuple of (average_loss, average_accuracy)
    """
    model.eval()

    total_loss = 0.0
    correct = 0
    total = 0

    with torch.no_grad():
        progress_bar = tqdm(val_loader, desc="Evaluating", leave=False)

        for images, labels in progress_bar:
            # Move to device
            images = images.to(device)
            labels = labels.to(device)

            # Forward pass
            outputs = model(images)
            loss = criterion(outputs, labels)

            # Statistics
            total_loss += loss.item()
            _, predicted = torch.max(outputs.data, 1)
            total += labels.size(0)
            correct += (predicted == labels).sum().item()

    avg_loss = total_loss / len(val_loader)
    avg_accuracy = 100 * correct / total

    return avg_loss, avg_accuracy


def get_predictions(
    model: nn.Module, data_loader: DataLoader, device: str = "cpu"
) -> Tuple[list, list]:
    """
    Get predictions for entire dataset

    Args:
        model: Model to get predictions from
        data_loader: Data loader
        device: Device to run on

    Returns:
        Tuple of (all_predictions, all_labels)
    """
    model.eval()

    all_predictions = []
    all_labels = []

    with torch.no_grad():
        for images, labels in tqdm(
            data_loader, desc="Getting predictions", leave=False
        ):
            images = images.to(device)

            outputs = model(images)
            _, predicted = torch.max(outputs.data, 1)

            all_predictions.extend(predicted.cpu().numpy().tolist())
            all_labels.extend(labels.numpy().tolist())

    return all_predictions, all_labels
