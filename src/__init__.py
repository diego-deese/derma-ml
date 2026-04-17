"""
ML Training Package
ResNet-50 ISIC 2019 Skin Lesion Classification with Grad-CAM
"""

__version__ = "0.1.0"

from .config import get_config
from .model_utils import build_model, load_model, save_checkpoint, load_checkpoint
from .dataset import ISICDataset, get_data_loaders
from .trainer import train_one_epoch, evaluate
from .augmentation import get_transforms
from .gradcam_utils import compute_gradcam, prepare_image
from .visualization import visualize_gradcam, visualize_multiple, visualize_all_classes
from .metrics import compute_metrics

__all__ = [
    "get_config",
    "build_model",
    "load_model",
    "save_checkpoint",
    "load_checkpoint",
    "ISICDataset",
    "get_data_loaders",
    "train_one_epoch",
    "evaluate",
    "get_transforms",
    "compute_gradcam",
    "prepare_image",
    "visualize_gradcam",
    "visualize_multiple",
    "visualize_all_classes",
    "compute_metrics",
]
