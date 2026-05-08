"""Configuration for the Retinal Disease Detection Model"""
import os
from pathlib import Path

# Project paths
PROJECT_ROOT = Path(__file__).parent.parent
DATA_DIR = PROJECT_ROOT / "data"
MODELS_DIR = PROJECT_ROOT / "models"
LOGS_DIR = PROJECT_ROOT / "logs"

# Create directories if they don't exist
for directory in [DATA_DIR, MODELS_DIR, LOGS_DIR]:
    directory.mkdir(parents=True, exist_ok=True)

# Model configuration
MODEL_CONFIG = {
    "image_size": 512,
    "batch_size": 32,
    "num_epochs": 100,
    "learning_rate": 1e-4,
    "weight_decay": 1e-5,
    "warmup_epochs": 5,
    "num_workers": 4,
    "device": "cuda",
    "seed": 42,
}

# Disease classes
DISEASE_CLASSES = {
    0: "Normal",
    1: "Diabetic Retinopathy",
    2: "Age-Related Macular Degeneration",
    3: "Glaucoma",
    4: "Retinal Detachment",
}

NUM_CLASSES = len(DISEASE_CLASSES)

# Data augmentation config
AUGMENTATION_CONFIG = {
    "brightness": 0.2,
    "contrast": 0.2,
    "saturation": 0.2,
    "hue": 0.1,
    "rotation": 30,
    "shift": 0.1,
    "scale": 0.2,
    "dropout": 0.1,
}

# StyleGAN config
STYLEGAN_CONFIG = {
    "latent_dim": 512,
    "image_channels": 3,
    "num_layers": 8,
    "fmap_base": 8192,
    "fmap_decay": 1.0,
    "fmap_min": 1,
    "fmap_max": 512,
}
STYLEGAN_CHECKPOINT_PATH = MODELS_DIR / "stylegan.pth"

# Training config
TRAINING_CONFIG = {
    "optimizer": "adamw",
    "scheduler": "cosine",
    "loss_fn": "cross_entropy",
    "use_amp": True,
    "gradient_accumulation_steps": 2,
    "max_grad_norm": 1.0,
    "patience": 10,
    "min_delta": 1e-4,
}

# Evaluation metrics
METRICS = ["accuracy", "precision", "recall", "f1", "roc_auc"]

# File paths
MODEL_SAVE_PATH = MODELS_DIR / "retinal_detector.pth"
CHECKPOINT_PATH = MODELS_DIR / "checkpoint.pth"
LOG_PATH = LOGS_DIR / "training.log"
