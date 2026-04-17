"""
Grad-CAM utilities for model interpretability
Generates and processes Grad-CAM heatmaps for visualization
"""

import torch
import torch.nn.functional as F
import numpy as np
from PIL import Image
from typing import Optional, Tuple


class GradCAMHook:
    """Hook to capture gradients for Grad-CAM computation"""

    def __init__(self):
        self.gradients = None
        self.activations = None

    def save_activation(self, module, input, output):
        """Forward hook to save activations"""
        self.activations = output.detach()

    def save_gradient(self, module, input, output):
        """Backward hook to save gradients"""
        self.gradients = output[0].detach()


def prepare_image(img_pil: Image.Image, img_size: int = 224) -> torch.Tensor:
    """
    Prepare PIL image for model input

    Args:
        img_pil: PIL Image object
        img_size: Target image size

    Returns:
        Tensor normalized and resized for model
    """
    from torchvision import transforms as T

    transform = T.Compose(
        [
            T.Resize((img_size, img_size)),
            T.ToTensor(),
            T.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
        ]
    )

    return transform(img_pil).unsqueeze(0)


def get_prediction(
    model: torch.nn.Module,
    input_tensor: torch.Tensor,
    class_names: list,
    device: str = "cpu",
) -> Tuple[int, float, str]:
    """
    Get model prediction for input

    Args:
        model: Model to get prediction from
        input_tensor: Input tensor (batch_size, 3, H, W)
        class_names: List of class names
        device: Device to run on

    Returns:
        Tuple of (predicted_class, confidence, class_name)
    """
    model.eval()
    input_tensor = input_tensor.to(device)

    with torch.no_grad():
        outputs = model(input_tensor)
        probabilities = F.softmax(outputs, dim=1)
        confidence, predicted = torch.max(probabilities, 1)

    predicted_class = predicted.item()
    confidence_value = confidence.item()
    class_name = (
        class_names[predicted_class]
        if predicted_class < len(class_names)
        else "Unknown"
    )

    return predicted_class, confidence_value, class_name


def compute_gradcam(
    model: torch.nn.Module,
    input_tensor: torch.Tensor,
    target_class: int,
    target_layer: str = "layer4",
    device: str = "cpu",
) -> np.ndarray:
    """
    Compute Grad-CAM heatmap for given input and target class

    Args:
        model: Model to compute Grad-CAM for
        input_tensor: Input tensor (1, 3, H, W)
        target_class: Target class index for gradient computation
        target_layer: Name of layer to compute Grad-CAM for
        device: Device to run on

    Returns:
        Grad-CAM heatmap as numpy array (H, W)
    """
    model.eval()
    input_tensor = input_tensor.to(device).requires_grad_(True)

    # Get the target layer
    target_layer_module = dict(model.named_modules())[target_layer]

    # Create hooks
    hook = GradCAMHook()
    forward_hook = target_layer_module.register_forward_hook(hook.save_activation)
    backward_hook = target_layer_module.register_backward_hook(hook.save_gradient)

    try:
        # Forward pass
        outputs = model(input_tensor)

        # Zero gradients
        model.zero_grad()

        # Backward pass for target class
        target_score = outputs[0, target_class]
        target_score.backward()

        # Compute Grad-CAM
        gradients = hook.gradients[0]  # (C, H, W)
        activations = hook.activations[0]  # (C, H, W)

        # Compute weights (average gradients across spatial dimensions)
        weights = torch.mean(gradients, dim=(1, 2))  # (C,)

        # Weighted combination of activations
        cam = torch.sum(weights[:, None, None] * activations, dim=0)  # (H, W)

        # ReLU to get only positive contributions
        cam = F.relu(cam)

        # Normalize to 0-1
        cam_min = cam.min()
        cam_max = cam.max()
        if cam_max - cam_min > 0:
            cam = (cam - cam_min) / (cam_max - cam_min)

        return cam.cpu().detach().numpy()

    finally:
        # Remove hooks
        forward_hook.remove()
        backward_hook.remove()


def resize_gradcam(gradcam: np.ndarray, target_size: Tuple[int, int]) -> np.ndarray:
    """
    Resize Grad-CAM heatmap to target size

    Args:
        gradcam: Grad-CAM heatmap
        target_size: Target (H, W)

    Returns:
        Resized heatmap
    """
    from cv2 import resize, INTER_LINEAR

    return resize(gradcam, (target_size[1], target_size[0]), interpolation=INTER_LINEAR)


def apply_colormap(heatmap: np.ndarray, colormap_name: str = "jet") -> np.ndarray:
    """
    Apply colormap to heatmap

    Args:
        heatmap: Grayscale heatmap (0-1)
        colormap_name: Name of colormap

    Returns:
        RGB heatmap (0-255)
    """
    import matplotlib.cm as cm
    import matplotlib.colors as mcolors

    # Get colormap
    cmap = cm.get_cmap(colormap_name)

    # Apply colormap
    colored_heatmap = cmap(heatmap)

    # Convert to 0-255 range
    return (colored_heatmap[:, :, :3] * 255).astype(np.uint8)
