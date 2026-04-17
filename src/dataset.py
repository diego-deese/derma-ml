"""
Dataset module for ISIC 2019 skin lesion classification
Handles loading from HuggingFace Hub and creating DataLoaders
"""

import torch
from torch.utils.data import Dataset, DataLoader, WeightedRandomSampler
from datasets import load_dataset
from PIL import Image
from typing import Optional, Tuple, List, Dict
from collections import Counter
import numpy as np

from .augmentation import get_transforms


class ISICDataset(Dataset):
    """
    Custom PyTorch Dataset wrapper for ISIC 2019 dataset from HuggingFace Hub
    """

    def __init__(
        self,
        hf_dataset,
        transform: Optional[object] = None,
        class_names: Optional[List[str]] = None,
    ):
        """
        Initialize ISICDataset

        Args:
            hf_dataset: HuggingFace dataset object
            transform: Optional torchvision transforms
            class_names: Optional list of class names for mapping
        """
        self.dataset = hf_dataset
        self.transform = transform
        self.class_names = class_names or []

    def __len__(self) -> int:
        """Get dataset length"""
        return len(self.dataset)

    def __getitem__(self, idx: int) -> Tuple[torch.Tensor, int]:
        """
        Get item from dataset

        Args:
            idx: Index of item to retrieve

        Returns:
            Tuple of (image_tensor, label)
        """
        item = self.dataset[idx]

        # Get image and convert to PIL if necessary
        image = item["image"]
        if not isinstance(image, Image.Image):
            image = Image.fromarray(image)

        # Apply transforms if provided
        if self.transform:
            image = self.transform(image)

        # Get label
        label = item["label"]

        return image, label


def load_isic2019_dataset(
    dataset_name: str = "Atoany/ISIC2019", cache_dir: Optional[str] = None
) -> Tuple[Dict, List[str]]:
    """
    Load ISIC 2019 dataset from HuggingFace Hub

    Args:
        dataset_name: HuggingFace dataset identifier
        cache_dir: Optional cache directory for dataset

    Returns:
        Tuple of (dataset_dict, class_names)
    """
    # Load from HuggingFace Hub
    dataset = load_dataset(dataset_name, cache_dir=cache_dir)

    # Get class names from dataset
    class_names = dataset["train"].features["label"].names

    return dataset, class_names


def split_dataset(dataset, train_split: float = 0.8, val_split: float = 0.1) -> Tuple:
    """
    Split dataset into train/val/test sets

    Args:
        dataset: HuggingFace dataset
        train_split: Ratio for training data
        val_split: Ratio for validation data

    Returns:
        Tuple of (train_dataset, val_dataset, test_dataset)
    """
    # Assume dataset already has splits or combine if needed
    if "train" in dataset and "validation" in dataset and "test" in dataset:
        return dataset["train"], dataset["validation"], dataset["test"]

    # If single split, manually split
    full_data = dataset["train"] if "train" in dataset else dataset

    # Calculate split indices
    total_size = len(full_data)
    train_size = int(total_size * train_split)
    val_size = int(total_size * val_split)

    # Split dataset
    train_data = full_data.select(range(train_size))
    val_data = full_data.select(range(train_size, train_size + val_size))
    test_data = full_data.select(range(train_size + val_size, total_size))

    return train_data, val_data, test_data


def compute_class_weights(dataset, num_classes: int) -> torch.Tensor:
    """
    Compute class weights for imbalanced dataset (inverse frequency weighting)

    Args:
        dataset: Dataset to analyze
        num_classes: Number of classes

    Returns:
        Tensor of class weights
    """
    # Get all labels
    labels = np.array([item["label"] for item in dataset])

    # Count occurrences of each class
    class_counts = Counter(labels)

    # Compute inverse frequency weights
    total_samples = len(dataset)
    weights = []

    for class_idx in range(num_classes):
        count = class_counts.get(class_idx, 1)  # Avoid division by zero
        weight = total_samples / (num_classes * count)
        weights.append(weight)

    return torch.FloatTensor(weights)


def get_weighted_sampler(dataset, num_classes: int) -> WeightedRandomSampler:
    """
    Create WeightedRandomSampler for imbalanced dataset

    Args:
        dataset: Dataset to sample from
        num_classes: Number of classes

    Returns:
        WeightedRandomSampler instance
    """
    # Get class weights
    class_weights = compute_class_weights(dataset, num_classes)

    # Get weights for each sample
    labels = np.array([item["label"] for item in dataset])
    sample_weights = class_weights[labels]

    # Create sampler
    sampler = WeightedRandomSampler(
        weights=sample_weights, num_samples=len(dataset), replacement=True
    )

    return sampler


def get_data_loaders(
    config, dataset_name: str = "Atoany/ISIC2019", cache_dir: Optional[str] = None
) -> Tuple[DataLoader, DataLoader, DataLoader, List[str]]:
    """
    Create train, validation, and test DataLoaders

    Args:
        config: Configuration object with batch_size, image_size, etc.
        dataset_name: HuggingFace dataset name
        cache_dir: Optional cache directory for dataset

    Returns:
        Tuple of (train_loader, val_loader, test_loader, class_names)
    """
    # Load dataset
    dataset, class_names = load_isic2019_dataset(dataset_name, cache_dir)

    # Split dataset
    train_data, val_data, test_data = split_dataset(
        dataset, train_split=config.train_split, val_split=config.val_split
    )

    # Create transforms
    train_transform = get_transforms(config.image_size, is_train=True)
    val_transform = get_transforms(config.image_size, is_train=False)

    # Create custom datasets
    train_dataset = ISICDataset(
        train_data, transform=train_transform, class_names=class_names
    )
    val_dataset = ISICDataset(
        val_data, transform=val_transform, class_names=class_names
    )
    test_dataset = ISICDataset(
        test_data, transform=val_transform, class_names=class_names
    )

    # Create weighted sampler for training (to handle class imbalance)
    train_sampler = get_weighted_sampler(train_data, config.num_classes)

    # Create DataLoaders
    train_loader = DataLoader(
        train_dataset,
        batch_size=config.batch_size,
        sampler=train_sampler,
        num_workers=0,
        pin_memory=(config.device == "cuda"),
    )

    val_loader = DataLoader(
        val_dataset,
        batch_size=config.batch_size,
        shuffle=False,
        num_workers=0,
        pin_memory=(config.device == "cuda"),
    )

    test_loader = DataLoader(
        test_dataset,
        batch_size=config.batch_size,
        shuffle=False,
        num_workers=0,
        pin_memory=(config.device == "cuda"),
    )

    return train_loader, val_loader, test_loader, class_names
