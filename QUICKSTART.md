# Quick Start Guide - ML Training Project

This guide will get you up and running in minutes using **Taskfile** (recommended).

## Table of Contents

1. [Installation](#installation)
2. [One-Time Setup](#one-time-setup)
3. [Quick Commands](#quick-commands)
4. [Common Workflows](#common-workflows)
5. [Direct CLI (Alternative)](#direct-cli-alternative)

---

## Installation

### 1. Install Project Dependencies

```bash
cd ml-training
uv sync
```

### 2. Install Taskfile (Recommended)

**macOS (Homebrew):**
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

**Verify installation:**
```bash
task --version
```

---

## One-Time Setup

```bash
# Install Python dependencies and configure HuggingFace
task setup
```

This automatically:
- ✅ Installs all project dependencies
- ✅ Configures HuggingFace Hub authentication (for ISIC 2019 dataset)
- ✅ Verifies your setup is complete

---

## Quick Commands

### 📊 Check Your Environment

```bash
task info
```

Shows Python version, PyTorch/CUDA status, and GPU info.

### 🚀 Train the Model

```bash
# Quick test (2 epochs, CPU)
task train

# Full training (20 epochs, GPU) - RECOMMENDED
task train-gpu

# Resume from checkpoint
task train-resume
```

### 📈 Evaluate Model

```bash
# Evaluate on GPU
task eval

# Evaluate on CPU
task eval-cpu
```

### 🎨 Visualize with Grad-CAM

```bash
# Interactive visualization menu
task visualize

# Single image Grad-CAM
task visualize-single

# All test classes Grad-CAM
task visualize-all
```

### 🔄 Complete Pipeline (One Command!)

```bash
# Full workflow: train → evaluate → visualize
task workflow-gpu
```

### 🧹 Cleanup

```bash
# Remove training outputs and cache
task clean

# Deep clean (also removes trained models)
task clean-all
```

### 📋 Get Help

```bash
# List all available tasks
task --list

# Show this guide
task help
```

---

## Common Workflows

### Workflow 1: First Time Training

```bash
# 1. Setup (one time only)
task setup

# 2. Test on CPU to make sure everything works
task train

# 3. Full GPU training
task train-gpu

# 4. Evaluate results
task eval

# 5. Generate visualizations
task visualize-all
```

### Workflow 2: Resume Training

```bash
# Resume from your latest checkpoint
task train-resume

# Evaluate updated model
task eval

# New visualizations
task visualize-all
```

### Workflow 3: Production (Full Pipeline)

```bash
# Complete pipeline in one command
task workflow-gpu
```

This automatically runs:
1. ✅ 20 epochs of GPU training
2. ✅ Model evaluation
3. ✅ Grad-CAM visualizations for all classes

### Workflow 4: Development/Iteration

```bash
# Quick CPU testing
task train

# Quick evaluation
task eval-cpu

# Quick visualization
task visualize-single
```

---

## Direct CLI (Alternative)

If you prefer using Python directly instead of Taskfile:

### Training

```bash
# Default settings
python scripts/train.py

# Custom parameters
python scripts/train.py \
    --epochs 30 \
    --batch-size 64 \
    --learning-rate 0.001 \
    --device gpu

# Resume training
python scripts/train.py \
    --resume-latest \
    --device gpu
```

### Evaluation

```bash
python scripts/evaluate.py --device gpu
```

### Visualization

```bash
# Interactive mode
python scripts/visualize.py --mode interactive

# Single image
python scripts/visualize.py --mode single

# All classes
python scripts/visualize.py --mode all_classes
```

---

## Project Structure

```
ml-training/
├── src/                          # Reusable modules
│   ├── config.py                 # Configuration & CLI args
│   ├── dataset.py                # Data loading
│   ├── augmentation.py           # Data augmentation
│   ├── model_utils.py            # Model management
│   ├── trainer.py                # Training loops
│   ├── gradcam_utils.py          # Grad-CAM computation
│   ├── visualization.py          # Visualization functions
│   └── metrics.py                # Classification metrics
│
├── scripts/                      # Entry point scripts
│   ├── train.py                  # Training script
│   ├── evaluate.py               # Evaluation script
│   └── visualize.py              # Visualization script
│
├── models/                       # Saved models
├── outputs/                      # Training outputs
├── Taskfile.yml                  # Task runner configuration
├── pyproject.toml                # Project dependencies
└── README.md                     # Full documentation
```

---

## Tips

✅ **Use Taskfile for:**
- Reproducible workflows
- Quick, easy-to-remember commands
- Automation and batch processing

✅ **Use Direct CLI for:**
- Advanced customization
- Scripting and automation
- Integration with other tools

📚 **For more details:**
- See `README.md` for full project documentation (Taskfile section included)
- Run `task help` for quick reference

---

## Troubleshooting

| Issue | Solution |
|-------|----------|
| `task: command not found` | Install Taskfile (see above) |
| `ModuleNotFoundError` | Run `task setup` |
| GPU not detected | Run `task info` to check CUDA status |
| Training stuck | Stop with Ctrl+C, then `task train-resume` |
| Need help | Run `task help` or `task --list` |

---

## Next Steps

1. ✅ Run `task setup` (one time)
2. ✅ Run `task train` (test)
3. ✅ Run `task train-gpu` (real training)
4. ✅ Run `task eval` (evaluation)
5. ✅ Run `task visualize-all` (Grad-CAM)

**That's it! Happy training! 🚀**


ARGUMENTOS CLI PRINCIPALES
===========================

ENTRENAMIENTO:
  --epochs 20                 # Número de épocas
  --batch-size 32             # Tamaño de batch
  --lr-head 1e-3              # Learning rate para cabeza clasificadora
  --lr-backbone 1e-4          # Learning rate para ResNet backbone
  --unfreeze-epoch 3          # Época para descongelar backbone
  --label-smoothing 0.1       # Factor de label smoothing
  --weight-decay 1e-4         # L2 regularization

CHECKPOINTS:
  --checkpoint PATH           # Ruta del checkpoint a cargar
  --resume-from-epoch         # Reanudar desde epoch del checkpoint
  --output-dir outputs        # Directorio de salida
  --save-interval 5           # Guardar checkpoint cada N épocas

DISPOSITIVO Y DATOS:
  --device cuda               # 'cpu' o 'cuda'
  --image-size 224            # Tamaño de imagen de entrada
  --batch-size 32             # Reducir si hay "Out of Memory"

GRAD-CAM:
  --enable-gradcam            # Activar visualización Grad-CAM
  --gradcam-layer layer4      # Layer objetivo para Grad-CAM
  --gradcam-interval 5        # Intervalo en épocas


WORKFLOW TÍPICO
===============

1. Entrenar modelo:
   python scripts/train.py --epochs 20 --batch-size 32 --device cuda

2. Evaluar en test set:
   python scripts/evaluate.py --checkpoint models/resnet50_isic2019_v2_best.pth

3. Generar visualizaciones:
   python scripts/visualize.py \
       --checkpoint models/resnet50_isic2019_v2_best.pth \
       --mode multiple \
       --num-samples 10

4. Ver resultados:
   - outputs/training_log.json    # Métricas de entrenamiento
   - outputs/gradcam_visualizations/  # Visualizaciones
   - models/resnet50_isic2019_v2_best.pth  # Modelo entrenado


SOLUCIÓN DE PROBLEMAS
======================

1. Error: "Out of Memory"
   → Reducir batch size: --batch-size 16
   → O usar CPU: --device cpu

2. Error: "Dataset not found"
   → Hacer login: huggingface-cli login
   → Verificar conexión a internet

3. Entrenamiento lento:
   → Usar GPU: --device cuda
   → Aumentar batch size (si hay memoria)
   → Reducir log-interval

4. No se encuentra modelo preentrenado:
   → Verificar ruta: models/resnet50_isic2019_v2_best.pth
   → Primero entrenar: python scripts/train.py


CONFIGURACIÓN AVANZADA
======================

# Ver TODOS los argumentos disponibles:
python scripts/train.py --help

# Training strategy: fase 1 (solo cabeza) + fase 2 (full model)
#   Épocas 1-3: Backbone congelado, LR head=1e-3
#   Épocas 4-20: Backbone descongelado, LR head=1e-3, LR backbone=1e-4

# Regularización aplicada:
#   - Class weighting (inverse frequency)
#   - Label smoothing (0.1)
#   - Dropout (0.4 y 0.3)
#   - L2 regularization (weight_decay=1e-4)
#   - CosineAnnealingLR scheduler
#   - WeightedRandomSampler para class imbalance

# Data augmentation (training):
#   - RandomResizedCrop(224, scale=(0.7, 1.0))
#   - RandomHorizontalFlip(p=0.5)
#   - RandomVerticalFlip(p=0.3)
#   - ColorJitter(brightness/contrast/saturation/hue)
#   - RandomRotation(30°)
#   - Normalization ImageNet


ARCHIVOS IMPORTANTES
====================

README.md                    # Documentación completa (LÉER PRIMERO)
requirements.txt             # Dependencias Python
src/config.py                # Todos los parámetros y opciones CLI
scripts/train.py             # Script principal - START HERE


PREGUNTAS FRECUENTES
====================

P: ¿Cuál es el tiempo de entrenamiento típico?
R: ~2-3 horas en GPU (CUDA), ~24+ horas en CPU

P: ¿Qué GPU se recomienda?
R: RTX 3080+ o similar con 8+ GB VRAM

P: ¿Puedo usar batch size más grande?
R: Sí, aumentar a 128 o 256 si tienes GPU potente

P: ¿Cómo vuelvo a empezar el entrenamiento?
R: Simplemente no pasar --checkpoint, o pasar --checkpoint sin --resume-from-epoch

P: ¿Dónde se guardan los resultados?
R: outputs/ para logs/checkpoints, models/ para modelo final

P: ¿Cómo interpretar las visualizaciones Grad-CAM?
R: Áreas rojas = regiones importantes para la predicción
   Áreas azules = regiones menos importantes
   Ver README.md para más detalles


REFERENCIAS
===========

- Dataset: ISIC 2019 (https://www.isic-archive.com/)
- Modelo: ResNet-50 (https://arxiv.org/abs/1512.03385)
- Grad-CAM: (https://arxiv.org/abs/1610.02055)

Para más información, lee:
1. README.md
2. src/config.py (para ver todos los parámetros)
3. Documentación de funciones en src/*.py
"""

print(__doc__)
