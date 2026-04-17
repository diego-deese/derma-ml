"""
Visualization utilities for model predictions and Grad-CAM
Provides functions for visualizing model interpretability
"""

import numpy as np
import matplotlib.pyplot as plt
from matplotlib.gridspec import GridSpec
import cv2
from PIL import Image
from typing import List, Optional, Tuple
import torch

from .gradcam_utils import (
    prepare_image,
    get_prediction,
    compute_gradcam,
    resize_gradcam,
    apply_colormap,
)


def overlay_gradcam_on_image(
    image: np.ndarray, gradcam: np.ndarray, alpha: float = 0.5, colormap: str = "jet"
) -> np.ndarray:
    """
    Overlay Grad-CAM heatmap on original image

    Args:
        image: Original RGB image (H, W, 3) in 0-255 range
        gradcam: Grad-CAM heatmap (H, W) in 0-1 range
        alpha: Blending factor for overlay
        colormap: Colormap name

    Returns:
        Blended image (H, W, 3) in 0-255 range
    """
    # Resize Grad-CAM to match image size
    gradcam_resized = resize_gradcam(gradcam, image.shape[:2])

    # Apply colormap
    colored_heatmap = apply_colormap(gradcam_resized, colormap)

    # Blend images
    blended = cv2.addWeighted(
        image.astype(np.float32),
        1 - alpha,
        colored_heatmap.astype(np.float32),
        alpha,
        0,
    )

    return np.clip(blended, 0, 255).astype(np.uint8)


def visualize_gradcam(
    img_pil: Image.Image,
    model: torch.nn.Module,
    class_names: List[str],
    true_label: Optional[int] = None,
    target_layer: str = "layer4",
    device: str = "cpu",
    image_size: int = 224,
    figsize: Tuple[int, int] = (15, 5),
) -> np.ndarray:
    """
    Visualize Grad-CAM for single image with 3-panel display

    Args:
        img_pil: PIL Image object
        model: Trained model
        class_names: List of class names
        true_label: Optional true label for comparison
        target_layer: Layer to compute Grad-CAM for
        device: Device to run on
        image_size: Input image size
        figsize: Figure size

    Returns:
        Figure as numpy array
    """
    # Prepare image
    input_tensor = prepare_image(img_pil, image_size)

    # Get prediction
    pred_class, confidence, pred_name = get_prediction(
        model, input_tensor, class_names, device
    )

    # Compute Grad-CAM
    gradcam = compute_gradcam(model, input_tensor, pred_class, target_layer, device)

    # Convert original image to numpy
    original_img = np.array(img_pil.resize((image_size, image_size)))

    # Create overlay
    overlay_img = overlay_gradcam_on_image(original_img, gradcam)

    # Create visualization
    fig, axes = plt.subplots(1, 3, figsize=figsize)

    # Original image
    axes[0].imshow(original_img)
    axes[0].set_title("Original Image")
    axes[0].axis("off")

    # Grad-CAM heatmap
    im = axes[1].imshow(gradcam, cmap="jet")
    axes[1].set_title("Grad-CAM Heatmap")
    axes[1].axis("off")
    plt.colorbar(im, ax=axes[1])

    # Overlay
    axes[2].imshow(overlay_img)
    title = f"Prediction: {pred_name}\nConfidence: {confidence:.2%}"
    if true_label is not None:
        true_name = (
            class_names[true_label] if true_label < len(class_names) else "Unknown"
        )
        title += f"\nGround Truth: {true_name}"
    axes[2].set_title(title)
    axes[2].axis("off")

    plt.tight_layout()

    # Convert figure to numpy array
    fig.canvas.draw()
    image_array = np.frombuffer(fig.canvas.tostring_rgb(), dtype=np.uint8)
    image_array = image_array.reshape(fig.canvas.get_width_height()[::-1] + (3,))

    plt.close(fig)

    return image_array


def visualize_multiple(
    image_list: List[Image.Image],
    model: torch.nn.Module,
    class_names: List[str],
    true_labels: Optional[List[int]] = None,
    target_layer: str = "layer4",
    device: str = "cpu",
    image_size: int = 224,
    num_cols: int = 3,
) -> None:
    """
    Visualize Grad-CAM for multiple images in a grid

    Args:
        image_list: List of PIL Image objects
        model: Trained model
        class_names: List of class names
        true_labels: Optional list of true labels
        target_layer: Layer to compute Grad-CAM for
        device: Device to run on
        image_size: Input image size
        num_cols: Number of columns in grid
    """
    num_images = len(image_list)
    num_rows = (num_images + num_cols - 1) // num_cols

    fig = plt.figure(figsize=(num_cols * 4, num_rows * 4))
    gs = GridSpec(num_rows, num_cols, figure=fig)

    for idx, img_pil in enumerate(image_list):
        row = idx // num_cols
        col = idx % num_cols
        ax = fig.add_subplot(gs[row, col])

        # Prepare image
        input_tensor = prepare_image(img_pil, image_size)

        # Get prediction
        pred_class, confidence, pred_name = get_prediction(
            model, input_tensor, class_names, device
        )

        # Compute Grad-CAM
        gradcam = compute_gradcam(model, input_tensor, pred_class, target_layer, device)

        # Convert original image to numpy
        original_img = np.array(img_pil.resize((image_size, image_size)))

        # Create overlay
        overlay_img = overlay_gradcam_on_image(original_img, gradcam, alpha=0.4)

        # Display
        ax.imshow(overlay_img)
        title = f"{pred_name}\n{confidence:.1%}"
        if true_labels and idx < len(true_labels):
            true_name = class_names[true_labels[idx]]
            is_correct = "✓" if true_labels[idx] == pred_class else "✗"
            title = f"{is_correct} {pred_name}\n{true_name}"
        ax.set_title(title)
        ax.axis("off")

    # Hide unused subplots
    for idx in range(num_images, num_rows * num_cols):
        row = idx // num_cols
        col = idx % num_cols
        ax = fig.add_subplot(gs[row, col])
        ax.axis("off")

    plt.tight_layout()
    plt.show()


def visualize_all_classes(
    img_pil: Image.Image,
    model: torch.nn.Module,
    class_names: List[str],
    target_layer: str = "layer4",
    device: str = "cpu",
    image_size: int = 224,
    figsize: Tuple[int, int] = (16, 10),
) -> None:
    """
    Visualize Grad-CAM for all classes for a single image

    Args:
        img_pil: PIL Image object
        model: Trained model
        class_names: List of class names
        target_layer: Layer to compute Grad-CAM for
        device: Device to run on
        image_size: Input image size
        figsize: Figure size
    """
    num_classes = len(class_names)
    num_cols = 4
    num_rows = (num_classes + num_cols - 1) // num_cols

    fig = plt.figure(figsize=figsize)
    gs = GridSpec(num_rows, num_cols, figure=fig)

    # Prepare image
    input_tensor = prepare_image(img_pil, image_size)
    original_img = np.array(img_pil.resize((image_size, image_size)))

    for class_idx in range(num_classes):
        row = class_idx // num_cols
        col = class_idx % num_cols
        ax = fig.add_subplot(gs[row, col])

        # Compute Grad-CAM for this class
        gradcam = compute_gradcam(model, input_tensor, class_idx, target_layer, device)

        # Create overlay
        overlay_img = overlay_gradcam_on_image(original_img, gradcam, alpha=0.4)

        # Display
        ax.imshow(overlay_img)
        ax.set_title(f"{class_names[class_idx]}")
        ax.axis("off")

    plt.tight_layout()
    plt.show()


def save_visualization(image_array: np.ndarray, output_path: str) -> None:
    """
    Save visualization image to file

    Args:
        image_array: Image as numpy array
        output_path: Path to save image
    """
    from pathlib import Path

    Path(output_path).parent.mkdir(parents=True, exist_ok=True)

    img = Image.fromarray(image_array)
    img.save(output_path)
    print(f"Visualization saved: {output_path}")
