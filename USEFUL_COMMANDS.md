# Useful Commands - ML Training

See **README.md** for Taskfile commands (recommended approach).

## Direct CLI Commands (Alternative)

If you prefer using Python directly instead of Taskfile:

### Setup Initial

```bash
# Instalar dependencias con uv
uv sync

# Autenticar con HuggingFace (necesario para dataset ISIC 2019)
huggingface-cli login
```

## Entrenamiento

### Básico (valores por defecto)
```bash
python scripts/train.py
```

### Personalizado
```bash
python scripts/train.py \
    --epochs 30 \
    --batch-size 64 \
    --lr-head 1e-3 \
    --lr-backbone 1e-4 \
    --device cuda
```

### Con Grad-CAM
```bash
python scripts/train.py \
    --epochs 20 \
    --enable-gradcam \
    --gradcam-interval 5 \
    --device cuda
```

### Reanudar desde checkpoint
```bash
# Continuar exactamente donde se quedó
python scripts/train.py \
    --checkpoint outputs/checkpoint_epoch_10.pth \
    --resume-from-epoch

# O cargar solo pesos y reiniciar optimizer
python scripts/train.py \
    --checkpoint models/resnet50_isic2019_v2_best.pth
```

### GPU optimizado (si tienes GPU potente con 8+ GB VRAM)
```bash
python scripts/train.py \
    --batch-size 128 \
    --epochs 20 \
    --device cuda
```

### CPU (lento pero funciona)
```bash
python scripts/train.py \
    --batch-size 16 \
    --epochs 20 \
    --device cpu
```

## Evaluación

### Evaluación básica
```bash
python scripts/evaluate.py \
    --checkpoint models/resnet50_isic2019_v2_best.pth
```

### Con GPU
```bash
python scripts/evaluate.py \
    --checkpoint models/resnet50_isic2019_v2_best.pth \
    --device cuda
```

## Visualización Grad-CAM

### Modo Single (una imagen con 3 paneles)
```bash
python scripts/visualize.py \
    --checkpoint models/resnet50_isic2019_v2_best.pth \
    --mode single \
    --device cuda
```

### Modo Multiple (grid de imágenes)
```bash
python scripts/visualize.py \
    --checkpoint models/resnet50_isic2019_v2_best.pth \
    --mode multiple \
    --num-samples 20 \
    --device cuda
```

### Modo All Classes (heatmaps para todas las clases)
```bash
python scripts/visualize.py \
    --checkpoint models/resnet50_isic2019_v2_best.pth \
    --mode all_classes \
    --device cuda
```

## Configuración y Parámetros

### Ver todos los argumentos disponibles
```bash
python scripts/train.py --help
```

### Argumentos principales

| Argumento | Por defecto | Descripción |
|-----------|------------|-------------|
| --epochs | 20 | Número de épocas |
| --batch-size | 32 | Tamaño de batch |
| --lr-head | 1e-3 | Learning rate cabeza |
| --lr-backbone | 1e-4 | Learning rate ResNet |
| --device | cpu | 'cpu' o 'cuda' |
| --output-dir | outputs | Directorio de salida |
| --checkpoint | None | Ruta a checkpoint |
| --resume-from-epoch | False | Reanudar desde epoch |
| --enable-gradcam | False | Activar Grad-CAM |

## Workflow Típico

```bash
# 1. Entrenar
python scripts/train.py \
    --epochs 20 \
    --batch-size 32 \
    --device cuda \
    --output-dir outputs

# 2. Evaluar
python scripts/evaluate.py \
    --checkpoint models/resnet50_isic2019_v2_best.pth \
    --device cuda

# 3. Visualizar
python scripts/visualize.py \
    --checkpoint models/resnet50_isic2019_v2_best.pth \
    --mode multiple \
    --num-samples 10 \
    --device cuda
```

## Solución de Problemas

### Out of Memory
```bash
# Reducir batch size
python scripts/train.py --batch-size 16

# O usar CPU
python scripts/train.py --device cpu --batch-size 8
```

### Entrenamiento lento
```bash
# Usar GPU
python scripts/train.py --device cuda

# O aumentar batch size (si hay memoria)
python scripts/train.py --batch-size 128
```

### Dataset no encontrado
```bash
# Hacer login en HuggingFace
huggingface-cli login

# Verificar conexión a internet
ping huggingface.co
```

## Resultados

Los resultados se guardan en:

```
outputs/
├── training_log.json           # Métricas de entrenamiento
├── checkpoint_epoch_10.pth     # Checkpoints intermedios
└── gradcam_visualizations/     # Visualizaciones (si están habilitadas)

models/
└── resnet50_isic2019_v2_best.pth  # Mejor modelo
```

## Ejemplos Avanzados

### Experimento con diferentes learning rates
```bash
python scripts/train.py \
    --epochs 20 \
    --lr-head 5e-4 \
    --lr-backbone 5e-5 \
    --weight-decay 1e-3 \
    --label-smoothing 0.2 \
    --device cuda
```

### Entrenar más épocas con checkpoints frecuentes
```bash
python scripts/train.py \
    --epochs 50 \
    --batch-size 64 \
    --save-interval 2 \
    --device cuda
```

### Fine-tuning avanzado
```bash
python scripts/train.py \
    --epochs 30 \
    --batch-size 128 \
    --unfreeze-epoch 5 \
    --lr-head 1e-3 \
    --lr-backbone 1e-5 \
    --weight-decay 1e-4 \
    --label-smoothing 0.1 \
    --device cuda
```

## Notas

- El dataset ISIC 2019 se descargará automáticamente la primera vez
- Los checkpoints se guardan automáticamente cada N épocas
- El mejor modelo se guarda en `models/resnet50_isic2019_v2_best.pth`
- Las métricas de entrenamiento se guardan en `outputs/training_log.json`
- Todos los comandos soportan `--help` para ver opciones adicionales

## For More Information

- Lee README.md para documentación completa
- Lee QUICKSTART.md para guía rápida
- Lee IMPLEMENTATION_SUMMARY.txt para detalles técnicos
- Ver src/config.py para todas las opciones de configuración
