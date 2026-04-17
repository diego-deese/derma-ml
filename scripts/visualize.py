"""
Visualization script for Grad-CAM interpretation
Generates Grad-CAM visualizations for trained models
"""

import sys
import torch
from pathlib import Path
from PIL import Image
import argparse

sys.path.insert(0, str(Path(__file__).parent.parent))

from src.config import get_default_config
from src.model_utils import load_model
from src.dataset import get_data_loaders
from src.visualization import (
    visualize_gradcam,
    visualize_multiple,
    visualize_all_classes,
    save_visualization,
)
from torch.utils.data import DataLoader


def main():
    """Main visualization function"""
    parser = argparse.ArgumentParser(
        description="Generate Grad-CAM visualizations for trained model"
    )
    parser.add_argument(
        "--checkpoint", type=str, required=True, help="Path to model checkpoint"
    )
    parser.add_argument(
        "--mode",
        type=str,
        choices=["single", "multiple", "all_classes"],
        default="multiple",
        help="Visualization mode",
    )
    parser.add_argument(
        "--num-samples", type=int, default=10, help="Number of samples to visualize"
    )
    parser.add_argument(
        "--device",
        type=str,
        default="cpu",
        choices=["cpu", "cuda"],
        help="Device to run on",
    )
    parser.add_argument(
        "--output-dir",
        type=str,
        default="outputs/gradcam_visualizations",
        help="Output directory for visualizations",
    )
    parser.add_argument(
        "--target-layer",
        type=str,
        default="layer4",
        help="Layer to compute Grad-CAM for",
    )
    parser.add_argument("--image-size", type=int, default=224, help="Input image size")

    args = parser.parse_args()

    # Setup config
    config = get_default_config()
    config.device = args.device
    config.image_size = args.image_size

    print("\n" + "=" * 70)
    print("Grad-CAM Visualization")
    print("=" * 70)
    print(f"Checkpoint: {args.checkpoint}")
    print(f"Mode: {args.mode}")
    print(f"Device: {args.device}")
    print("=" * 70 + "\n")

    # Create output directory
    output_path = Path(args.output_dir)
    output_path.mkdir(parents=True, exist_ok=True)

    # Load data
    print("Loading dataset...")
    _, _, test_loader, class_names = get_data_loaders(config)
    print(f"Classes: {class_names}")
    print(f"Test samples: {len(test_loader.dataset)}\n")

    # Load model
    print("Loading model...")
    model = load_model(args.checkpoint, len(class_names), args.device)
    print()

    # Get test samples
    test_images = []
    test_labels = []
    image_count = 0

    for batch_idx, (images, labels) in enumerate(test_loader):
        for i in range(len(images)):
            if image_count >= args.num_samples:
                break

            # Convert tensor back to PIL image
            img_tensor = images[i]
            # Denormalize
            img_tensor = img_tensor * torch.tensor([0.229, 0.224, 0.225]).view(3, 1, 1)
            img_tensor = img_tensor + torch.tensor([0.485, 0.456, 0.406]).view(3, 1, 1)
            img_tensor = img_tensor.clamp(0, 1)

            # Convert to PIL
            to_pil = lambda x: Image.fromarray(
                (x.permute(1, 2, 0).numpy() * 255).astype("uint8")
            )
            img_pil = to_pil(img_tensor)

            test_images.append(img_pil)
            test_labels.append(labels[i].item())
            image_count += 1

        if image_count >= args.num_samples:
            break

    print(f"Loaded {len(test_images)} test samples\n")

    # Generate visualizations
    print("Generating visualizations...")

    if args.mode == "single":
        # Single image with 3-panel display
        print("Single image visualization (3-panel)...\n")
        image_array = visualize_gradcam(
            test_images[0],
            model,
            class_names,
            true_label=test_labels[0],
            target_layer=args.target_layer,
            device=args.device,
            image_size=args.image_size,
        )

        output_file = output_path / "gradcam_single.png"
        save_visualization(image_array, str(output_file))
        print(f"Saved to: {output_file}\n")

    elif args.mode == "multiple":
        # Multiple images grid
        print(f"Multiple images visualization ({len(test_images)} samples)...\n")
        visualize_multiple(
            test_images,
            model,
            class_names,
            true_labels=test_labels,
            target_layer=args.target_layer,
            device=args.device,
            image_size=args.image_size,
            num_cols=5,
        )
        print("Displayed multiple images\n")

    elif args.mode == "all_classes":
        # All classes heatmaps
        print("All classes visualization...\n")
        visualize_all_classes(
            test_images[0],
            model,
            class_names,
            target_layer=args.target_layer,
            device=args.device,
            image_size=args.image_size,
        )
        print("Displayed all classes\n")

    print("=" * 70)
    print("Visualization completed!")
    print("=" * 70 + "\n")


if __name__ == "__main__":
    main()
