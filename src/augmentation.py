"""
Data augmentation pipelines for ISIC 2019 training
Provides training and validation/test transform pipelines
"""

from torchvision import transforms as T
from typing import Tuple


def get_transforms(image_size: int = 224, is_train: bool = True) -> T.Compose:
    """
    Get data augmentation transforms

    Args:
        image_size: Size of square input images (default: 224 for ResNet-50)
        is_train: If True, returns training augmentation. If False, returns validation augmentation

    Returns:
        Composed torchvision transforms
    """

    if is_train:
        return T.Compose(
            [
                # Geometric augmentation
                T.RandomResizedCrop(
                    image_size,
                    scale=(0.7, 1.0),
                    ratio=(0.75, 1.33),
                    interpolation=T.InterpolationMode.BILINEAR,
                ),
                T.RandomHorizontalFlip(p=0.5),
                T.RandomVerticalFlip(p=0.3),
                # Color augmentation
                T.ColorJitter(brightness=0.2, contrast=0.2, saturation=0.2, hue=0.1),
                # Rotation
                T.RandomRotation(degrees=30),
                # Convert to tensor and normalize
                T.ToTensor(),
                T.Normalize(
                    mean=[0.485, 0.456, 0.406],  # ImageNet normalization
                    std=[0.229, 0.224, 0.225],
                ),
            ]
        )
    else:
        # Validation/test transforms (no aggressive augmentation)
        return T.Compose(
            [
                T.Resize(256, interpolation=T.InterpolationMode.BILINEAR),
                T.CenterCrop(image_size),
                T.ToTensor(),
                T.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
            ]
        )
