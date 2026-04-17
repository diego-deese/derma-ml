# ResNet-50 ISIC 2019 Skin Lesion Classification

Complete deep learning pipeline for classifying 8 types of skin lesions from the ISIC 2019 dataset using ResNet-50 with fine-tuning, Grad-CAM visualization, and checkpoint management.

## Features

- **ResNet-50 Fine-tuning**: Pre-trained ImageNet weights with custom classification head
- **Progressive Unfreezing**: Freeze backbone initially, unfreeze with differential learning rates
- **Class Imbalance Handling**: WeightedRandomSampler + class-weighted loss + label smoothing
- **Checkpoint Management**: Save/load training checkpoints and resume training
- **Grad-CAM Visualization**: Model interpretability with attention visualization
- **CLI Configuration**: Command-line arguments for flexible training configurations
- **Comprehensive Metrics**: Classification report, confusion matrix, per-class metrics

## Project Structure

```
ml-training/
├── src/                              # Core modules
│   ├── __init__.py
│   ├── config.py                     # Configuration and CLI argument parsing
│   ├── augmentation.py               # Data augmentation pipelines
│   ├── dataset.py                    # ISICDataset class and data loading
│   ├── model_utils.py                # Model building, loading, checkpoints
│   ├── trainer.py                    # Training and evaluation loops
│   ├── gradcam_utils.py              # Grad-CAM computation
│   ├── visualization.py              # Visualization functions
│   └── metrics.py                    # Classification metrics
├── scripts/                          # Entry point scripts
│   ├── train.py                      # Main training script
│   ├── evaluate.py                   # Model evaluation script
│   └── visualize.py                  # Grad-CAM visualization script
├── models/                           # Saved models
│   └── resnet50_isic2019_v2_best.pth
├── outputs/                          # Training outputs
│   ├── training_log.json
│   ├── checkpoint_epoch_*.pth
│   └── gradcam_visualizations/
├── notebooks/
│   └── ResNet_ISIC2019_v2_GradCAM.ipynb
├── pyproject.toml
└── README.md
```

## Installation

1. **Navigate to the project directory**
```bash
cd ml-training
```

2. **Install dependencies using uv**
```bash
uv sync
```

If you don't have uv installed, you can install it with:
```bash
pip install uv
```

3. **Authenticate with HuggingFace Hub** (required for ISIC 2019 dataset)
```bash
huggingface-cli login
```

## Using Taskfile (Recommended) ⭐

For the best experience, use **Taskfile** for automated workflows. Tasks are reproducible, easy to remember, and handle all the complexity:

### Install Taskfile

**macOS:**
```bash
brew install task
```

**Windows (Chocolatey):**
```bash
choco install task
```

**Linux:**
```bash
sudo apt-get install go-task
```

For other options, see [Taskfile installation](https://taskfile.dev/installation).

### Common Tasks

```bash
# One-time setup
task setup

# Quick training on CPU (for testing)
task train

# Full training on GPU
task train-gpu

# Evaluate model
task eval

# Generate Grad-CAM visualizations
task visualize-all

# Complete pipeline (train + eval + visualize)
task workflow-gpu

# View all available tasks
task --list

# Get help
task help
```

### Why Use Taskfile?

| Feature | Direct CLI | Taskfile |
|---------|-----------|----------|
| Remember command | Need to memorize 20+ arguments | Just `task train-gpu` |
| Error handling | Manual error checking | Built-in validation |
| Workflow automation | Run 3+ commands manually | `task workflow-gpu` (one command) |
| Documentation | Scattered across README | `task help` built-in |
| Consistency | Easy to make mistakes | Standardized, repeatable |

## Quick Start

### Basic Training

Train for 20 epochs with default settings:
```bash
python scripts/train.py
```

### Training with Custom Parameters

```bash
python scripts/train.py \
    --epochs 30 \
    --batch-size 64 \
    --lr-head 5e-4 \
    --lr-backbone 1e-4 \
    --unfreeze-epoch 5 \
    --device cuda \
    --output-dir outputs
```

### Resume Training from Checkpoint

Resume training from epoch 10 and continue:
```bash
python scripts/train.py \
    --checkpoint outputs/checkpoint_epoch_10.pth \
    --resume-from-epoch
```

Or just load model weights and restart training:
```bash
python scripts/train.py \
    --checkpoint models/resnet50_isic2019_v2_best.pth
```

### Evaluate Trained Model

```bash
python scripts/evaluate.py \
    --checkpoint models/resnet50_isic2019_v2_best.pth \
    --device cuda \
    --batch-size 32
```

### Generate Grad-CAM Visualizations

Single image (3-panel display):
```bash
python scripts/visualize.py \
    --checkpoint models/resnet50_isic2019_v2_best.pth \
    --mode single \
    --device cuda
```

Multiple images grid:
```bash
python scripts/visualize.py \
    --checkpoint models/resnet50_isic2019_v2_best.pth \
    --mode multiple \
    --num-samples 20 \
    --device cuda
```

All classes heatmaps:
```bash
python scripts/visualize.py \
    --checkpoint models/resnet50_isic2019_v2_best.pth \
    --mode all_classes \
    --device cuda
```

## Training Arguments

### Core Training Parameters

| Argument | Default | Description |
|----------|---------|-------------|
| `--epochs` | 20 | Number of training epochs |
| `--batch-size` | 32 | Batch size (increase to 128 for GPU with 8+ GB VRAM) |
| `--lr-head` | 1e-3 | Learning rate for classification head |
| `--lr-backbone` | 1e-4 | Learning rate for ResNet backbone |
| `--weight-decay` | 1e-4 | L2 regularization parameter |
| `--label-smoothing` | 0.1 | Label smoothing factor (0-1) |
| `--unfreeze-epoch` | 3 | Epoch to start unfreezing backbone |

### Model Parameters

| Argument | Default | Description |
|----------|---------|-------------|
| `--num-classes` | 8 | Number of output classes |
| `--image-size` | 224 | Input image size (square) |
| `--dropout-head` | 0.4 | Dropout rate in first head layer |
| `--dropout-classifier` | 0.3 | Dropout rate in second head layer |

### Data Parameters

| Argument | Default | Description |
|----------|---------|-------------|
| `--dataset-name` | Atoany/ISIC2019 | HuggingFace dataset identifier |
| `--train-split` | 0.8 | Training data split ratio |
| `--val-split` | 0.1 | Validation data split ratio |

### Path and Device Parameters

| Argument | Default | Description |
|----------|---------|-------------|
| `--device` | cpu | Device: `cpu` or `cuda` |
| `--output-dir` | outputs | Directory for outputs and checkpoints |
| `--models-dir` | models | Directory for final trained models |
| `--data-dir` | data | Directory for cached datasets |

### Checkpoint Parameters

| Argument | Default | Description |
|----------|---------|-------------|
| `--checkpoint` | None | Path to checkpoint to load/resume |
| `--resume-from-epoch` | False | Resume training from checkpoint epoch (vs just loading weights) |

### Grad-CAM Parameters

| Argument | Default | Description |
|----------|---------|-------------|
| `--enable-gradcam` | False | Enable Grad-CAM visualization during training |
| `--gradcam-layer` | layer4 | Target layer for Grad-CAM |
| `--gradcam-interval` | 5 | Interval (epochs) for Grad-CAM visualization |

### Logging Parameters

| Argument | Default | Description |
|----------|---------|-------------|
| `--log-interval` | 10 | Interval for logging training progress |
| `--save-interval` | 5 | Interval (epochs) for saving checkpoints |

## Dataset

**ISIC 2019** from HuggingFace Hub (`Atoany/ISIC2019`)

### Classes (8 types of skin lesions)

1. **Melanoma** - Most dangerous form of skin cancer
2. **Melanocytic Nevus** - Common benign mole
3. **Basal Cell Carcinoma** - Most common type of skin cancer
4. **Actinic Keratosis** - Precancerous lesion
5. **Benign Keratosis** - Benign skin growth
6. **Dermatofibroma** - Benign fibrous skin tumor
7. **Vascular Lesion** - Abnormal blood vessel growth
8. **Squamous Cell Carcinoma** - Second most common skin cancer

### Data Split

- **Training**: 80% of data with augmentation
- **Validation**: 10% for hyperparameter tuning
- **Test**: 10% for final evaluation

## Model Architecture

### Backbone
- **ResNet-50** with ImageNet1K_V2 pretrained weights
- ~25.5M total parameters

### Custom Head
```
Dropout(0.4)
  ↓
Linear(2048 → 512)
  ↓
ReLU
  ↓
Dropout(0.3)
  ↓
Linear(512 → 8 classes)
```

### Training Strategy

**Phase 1 (Epochs 1-3)**: Freeze backbone, train head only
- Head learning rate: 1e-3 (higher)
- Rapidly adapts to ISIC2019 domain

**Phase 2 (Epochs 4-20)**: Unfreeze backbone with differential LRs
- Head learning rate: 1e-3 (unchanged)
- Backbone learning rate: 1e-4 (lower, prevent catastrophic forgetting)
- Fine-tune entire model

## Regularization

- **Class Weighting**: Inverse frequency weighting (handle class imbalance)
- **Label Smoothing**: 0.1 factor in loss function
- **Dropout**: 0.4 and 0.3 in head layers
- **L2 Regularization**: weight_decay=1e-4
- **CosineAnnealingLR**: Smooth learning rate decay
- **WeightedRandomSampler**: Oversample minority classes

## Data Augmentation

### Training Transforms
- `RandomResizedCrop(224, scale=(0.7,1.0))` - Random crop and resize
- `RandomHorizontalFlip(p=0.5)` - Horizontal flip
- `RandomVerticalFlip(p=0.3)` - Vertical flip
- `ColorJitter(0.2, 0.2, 0.2, 0.1)` - Color jitter
- `RandomRotation(30°)` - Random rotation
- ImageNet normalization

### Validation/Test Transforms
- `Resize(256)` - Resize to 256x256
- `CenterCrop(224)` - Center crop to 224x224
- ImageNet normalization (no augmentation)

## Training Outputs

### During Training
- **Progress bars** showing loss, accuracy per epoch
- **Console output** with train/val metrics
- **Console output** of checkpoint savings

### After Training
- `training_log.json` - Complete training history and configuration
- `resnet50_isic2019_v2_best.pth` - Best model (highest validation accuracy)
- `checkpoint_epoch_*.pth` - Periodic checkpoints (every 5 epochs by default)

### Checkpoint Contents
Each checkpoint includes:
- Model state dictionary
- Optimizer state dictionary  
- Current epoch
- Best validation accuracy
- Training configuration
- Training loss history
- Validation accuracy history

## Evaluation Metrics

After training, get detailed metrics:

```bash
python scripts/evaluate.py --checkpoint models/resnet50_isic2019_v2_best.pth
```

Generates:
- **Overall Metrics**: Accuracy, Precision, Recall, F1-Score
- **Per-Class Metrics**: Class-level precision, recall, F1, support
- **Classification Report**: Formatted sklearn report
- **Confusion Matrix**: For error analysis

## Grad-CAM Visualization

Grad-CAM shows which regions of the input image were important for the model's prediction.

### Visualization Modes

1. **Single Image (3-panel)**
   - Original image
   - Grad-CAM heatmap
   - Overlay heatmap on original

2. **Multiple Images Grid**
   - Overlay heatmaps for multiple samples
   - Shows predictions and ground truth

3. **All Classes**
   - Grad-CAM heatmap for each class
   - Useful for understanding per-class activation patterns

## Example Workflow

```bash
# 1. Train model
python scripts/train.py \
    --epochs 20 \
    --batch-size 32 \
    --device cuda

# 2. Evaluate on test set
python scripts/evaluate.py \
    --checkpoint models/resnet50_isic2019_v2_best.pth \
    --device cuda

# 3. Generate visualizations
python scripts/visualize.py \
    --checkpoint models/resnet50_isic2019_v2_best.pth \
    --mode multiple \
    --num-samples 20 \
    --device cuda
```

## Troubleshooting

### Out of Memory Error
- Reduce `--batch-size` (try 16, 8)
- Use `--device cpu` (slower but works)

### Dataset Not Found
- Ensure HuggingFace authentication: `huggingface-cli login`
- Check internet connection
- Dataset will be cached in `data/` directory

### Slow Training
- Use GPU: `--device cuda`
- Increase batch size (if memory allows)
- Reduce `--log-interval`

## Dependencies

See `requirements.txt` for complete list. Key packages:

- **PyTorch** 2.11.0 - Deep learning framework
- **torchvision** 0.26.0 - Computer vision utilities
- **datasets** 3.0.0 - HuggingFace dataset loading
- **pytorch-grad-cam** 1.4.8+ - Grad-CAM computation
- **scikit-learn** - Metrics and evaluation
- **matplotlib** - Visualization
- **opencv-python** - Image processing
- **tqdm** - Progress bars

## References

- **Dataset**: [ISIC 2019 Skin Lesion Images](https://www.isic-archive.com/)
- **Model**: [ResNet: Deep Residual Learning for Image Recognition](https://arxiv.org/abs/1512.03385)
- **Grad-CAM**: [Grad-CAM: Visual Explanations from Deep Networks via Gradient-based Localization](https://arxiv.org/abs/1610.02055)

## License

This project is part of the Universidad Compiladores ML Training course.

## Notes

- Original notebook: `notebooks/ResNet_ISIC2019_v2_GradCAM.ipynb`
- This code is refactored from the notebook into modular, production-ready components
- All functions support both CPU and GPU training
- Checkpoints are compatible across runs and environments
