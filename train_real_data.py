#!/usr/bin/env python3
"""
Training script using REAL retinal disease data from Kaggle
This addresses the issue of wrong predictions by training on actual disease data
"""
import os
import sys
import random
import logging
import argparse
from pathlib import Path
from datetime import datetime
from collections import Counter

import torch
import torch.nn as nn
import torch.optim as optim
import torch.nn.functional as F
from torch.utils.data import DataLoader
from torch.optim.lr_scheduler import CosineAnnealingWarmRestarts
from tqdm import tqdm
import numpy as np


# ─────────────────────────────────────────────────────────────────────────────
# Improved Loss Functions
# ─────────────────────────────────────────────────────────────────────────────

class FocalLoss(nn.Module):
    """
    Focal Loss: down-weights easy examples so the model focuses on hard ones.
    Great for imbalanced retinal disease datasets.
    gamma=2 is standard; alpha can be per-class class weights tensor.
    """
    def __init__(self, alpha=None, gamma=2.0, label_smoothing=0.1, reduction='mean'):
        super().__init__()
        self.alpha = alpha          # tensor of per-class weights or None
        self.gamma = gamma
        self.label_smoothing = label_smoothing
        self.reduction = reduction

    def forward(self, inputs, targets):
        # Label smoothing cross-entropy baseline
        ce_loss = F.cross_entropy(
            inputs, targets,
            weight=self.alpha,
            label_smoothing=self.label_smoothing,
            reduction='none'
        )
        # p_t = probability of true class
        pt = torch.exp(-F.cross_entropy(inputs, targets, reduction='none'))
        focal_weight = (1 - pt) ** self.gamma
        loss = focal_weight * ce_loss
        if self.reduction == 'mean':
            return loss.mean()
        elif self.reduction == 'sum':
            return loss.sum()
        return loss


def get_class_weights(labels, num_classes, device):
    """
    Compute inverse-frequency class weights to handle imbalanced datasets.
    Classes with fewer samples get higher weight.
    """
    counts = Counter(labels)
    total = len(labels)
    weights = []
    for i in range(num_classes):
        count = counts.get(i, 1)          # avoid divide by zero
        weights.append(total / (num_classes * count))
    return torch.tensor(weights, dtype=torch.float32, device=device)

# Import custom modules
from ml_backend.models import build_model
from ml_backend.data import RetinalImageDataset
from ml_backend.config import MODEL_CONFIG, DISEASE_CLASSES, MODELS_DIR, LOGS_DIR
from ml_backend.utils import MetricsCalculator, EarlyStopping, save_metrics_plot
from ml_backend.kaggle_dataset import (
    download_kaggle_dataset,
    explore_dataset,
    prepare_dataset_splits
)

# Setup logging
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s',
    handlers=[
        logging.FileHandler(LOGS_DIR / f'training_{datetime.now().strftime("%Y%m%d_%H%M%S")}.log'),
        logging.StreamHandler()
    ]
)
logger = logging.getLogger(__name__)


class RetinalDiseaseTrainer:
    """Enhanced trainer with real data support"""
    def __init__(self, model, device='cuda', config=None):
        self.model = model.to(device)
        self.device = device
        self.config = config or MODEL_CONFIG
        
        # Placeholder criterion — will be replaced once class weights are known
        self.criterion = nn.CrossEntropyLoss()

        # Optimizer
        self.optimizer = optim.AdamW(
            model.parameters(),
            lr=self.config['learning_rate'],
            weight_decay=self.config['weight_decay'],
        )

        # Scheduler
        self.scheduler = CosineAnnealingWarmRestarts(
            self.optimizer,
            T_0=10,
            T_mult=2,
            eta_min=1e-6,
        )

        # Early stopping
        self.early_stopping = EarlyStopping(
            patience=self.config.get('patience', 10),
            min_delta=self.config.get('min_delta', 1e-4),
        )

        # Metrics
        self.train_metrics = MetricsCalculator()
        self.val_metrics = MetricsCalculator()

        # History
        self.history = {
            'train_loss': [],
            'val_loss': [],
            'train_accuracy': [],
            'val_accuracy': [],
            'train_f1': [],
            'val_f1': [],
            'learning_rate': [],
        }

        logger.info("Trainer initialized with real data support")

    def set_class_weights(self, class_weights):
        """Set focal loss with computed class weights for imbalanced data."""
        self.criterion = FocalLoss(
            alpha=class_weights,
            gamma=2.0,
            label_smoothing=0.1,
        )
        logger.info(f"FocalLoss with class weights: {class_weights.tolist()}")
    
    def train_epoch(self, train_loader):
        """Train for one epoch"""
        self.model.train()
        self.train_metrics.reset()
        
        total_loss = 0
        progress_bar = tqdm(train_loader, desc="Training")
        
        for batch_idx, (images, labels) in enumerate(progress_bar):
            images = images.to(self.device)
            labels = labels.to(self.device)
            
            # Forward pass
            self.optimizer.zero_grad()
            outputs = self.model(images)
            loss = self.criterion(outputs, labels)
            
            # Backward pass
            loss.backward()
            
            # Gradient clipping
            if self.config.get('max_grad_norm'):
                torch.nn.utils.clip_grad_norm_(
                    self.model.parameters(),
                    self.config['max_grad_norm']
                )
            
            self.optimizer.step()
            
            # Update metrics
            self.train_metrics.update(outputs, labels)
            total_loss += loss.item()
            
            progress_bar.set_postfix({
                'loss': f'{loss.item():.4f}',
                'lr': f'{self.optimizer.param_groups[0]["lr"]:.2e}'
            })
        
        avg_loss = total_loss / len(train_loader)
        metrics = self.train_metrics.compute()
        
        return avg_loss, metrics
    
    def validate(self, val_loader):
        """Validate model"""
        self.model.eval()
        self.val_metrics.reset()
        
        total_loss = 0
        
        with torch.no_grad():
            progress_bar = tqdm(val_loader, desc="Validation")
            
            for images, labels in progress_bar:
                images = images.to(self.device)
                labels = labels.to(self.device)
                
                # Forward pass
                outputs = self.model(images)
                loss = self.criterion(outputs, labels)
                
                # Update metrics
                self.val_metrics.update(outputs, labels)
                total_loss += loss.item()
                
                progress_bar.set_postfix({'loss': f'{loss.item():.4f}'})
        
        avg_loss = total_loss / len(val_loader)
        metrics = self.val_metrics.compute()
        
        return avg_loss, metrics
    
    def fit(self, train_loader, val_loader, num_epochs=None):
        """Train the model"""
        num_epochs = num_epochs or self.config['num_epochs']
        
        logger.info(f"Starting training for {num_epochs} epochs on REAL data")
        logger.info(f"Train samples: {len(train_loader.dataset)}")
        logger.info(f"Val samples: {len(val_loader.dataset)}")
        
        best_val_acc = 0
        
        for epoch in range(num_epochs):
            logger.info(f"\n{'='*60}")
            logger.info(f"Epoch {epoch+1}/{num_epochs}")
            logger.info(f"{'='*60}")
            
            # Train
            train_loss, train_metrics = self.train_epoch(train_loader)
            
            # Validate
            val_loss, val_metrics = self.validate(val_loader)
            
            # Update scheduler
            self.scheduler.step()
            
            # Log metrics
            logger.info(
                f"Train - Loss: {train_loss:.4f}, Acc: {train_metrics.get('accuracy', 0):.4f}, "
                f"F1: {train_metrics.get('f1', 0):.4f}, AUC: {train_metrics.get('roc_auc', 0):.4f}"
            )
            logger.info(
                f"Val   - Loss: {val_loss:.4f}, Acc: {val_metrics.get('accuracy', 0):.4f}, "
                f"F1: {val_metrics.get('f1', 0):.4f}, AUC: {val_metrics.get('roc_auc', 0):.4f}"
            )
            
            # Update history
            self.history['train_loss'].append(train_loss)
            self.history['val_loss'].append(val_loss)
            self.history['train_accuracy'].append(train_metrics.get('accuracy', 0))
            self.history['val_accuracy'].append(val_metrics.get('accuracy', 0))
            self.history['train_f1'].append(train_metrics.get('f1', 0))
            self.history['val_f1'].append(val_metrics.get('f1', 0))
            self.history['learning_rate'].append(self.optimizer.param_groups[0]['lr'])
            
            # Early stopping
            self.early_stopping(val_loss)
            if self.early_stopping.early_stop:
                logger.info(f"Early stopping triggered at epoch {epoch+1}")
                break
            
            # Save best model
            if val_metrics.get('accuracy', 0) > best_val_acc:
                best_val_acc = val_metrics.get('accuracy', 0)
                self.save_checkpoint(MODELS_DIR / 'best_model.pth')
                logger.info(f"✓ Saved best model with accuracy: {best_val_acc:.4f}")
        
        logger.info("\n" + "="*60)
        logger.info("Training Complete!")
        logger.info("="*60)
        
        # Save final model
        self.save_checkpoint(MODELS_DIR / 'final_model.pth')
        
        # Save plots
        save_metrics_plot(self.history, LOGS_DIR)
        logger.info(f"Metrics plots saved to {LOGS_DIR}")
        
        # Print classification report
        logger.info("\nFinal Validation Classification Report:")
        logger.info(self.val_metrics.get_classification_report(
            disease_names=list(DISEASE_CLASSES.values())
        ))
    
    def save_checkpoint(self, path):
        """Save model checkpoint"""
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        
        checkpoint = {
            'model_state_dict': self.model.state_dict(),
            'optimizer_state_dict': self.optimizer.state_dict(),
            'scheduler_state_dict': self.scheduler.state_dict(),
            'history': self.history,
        }
        
        torch.save(checkpoint, path)
        logger.info(f"Checkpoint saved to {path}")


def main(args):
    """Main training with real Kaggle data"""

    # ── Full deterministic seed setup ──────────────────────────────────────────
    seed = MODEL_CONFIG['seed']
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
    # ──────────────────────────────────────────────────────────────────────────

    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    logger.info(f"Using device: {device}")
    
    # Download dataset
    logger.info("\n" + "="*60)
    logger.info("DOWNLOADING REAL RETINAL DISEASE DATA FROM KAGGLE")
    logger.info("="*60)
    
    try:
        dataset_path = download_kaggle_dataset(force=args.force_download)
    except Exception as e:
        logger.error(f"Failed to download dataset: {e}")
        logger.error("Make sure you have:")
        logger.error("  1. Installed kagglehub: pip install kagglehub")
        logger.error("  2. Set Kaggle API credentials in ~/.kaggle/kaggle.json")
        sys.exit(1)
    
    # Explore dataset
    logger.info("\nExploring dataset structure...")
    explore_dataset(dataset_path)
    
    # Prepare splits
    logger.info("\nPreparing train/val/test splits...")
    train_images, train_labels, val_images, val_labels, test_images, test_labels = prepare_dataset_splits(
        dataset_path,
        train_split=0.7,
        val_split=0.15,
        test_split=0.15
    )
    
    # Create datasets
    logger.info("\nCreating PyTorch datasets...")
    train_dataset = RetinalImageDataset(
        image_paths=train_images,
        labels=train_labels,
        augment=True,
        image_size=MODEL_CONFIG['image_size'],
    )
    
    val_dataset = RetinalImageDataset(
        image_paths=val_images,
        labels=val_labels,
        augment=False,
        image_size=MODEL_CONFIG['image_size'],
    )
    
    # num_workers=0 on Windows avoids DataLoader multiprocessing issues
    _num_workers = 0 if os.name == 'nt' else 4
    pin_memory = torch.cuda.is_available()

    # Create dataloaders
    train_loader = DataLoader(
        train_dataset,
        batch_size=MODEL_CONFIG['batch_size'],
        shuffle=True,
        num_workers=_num_workers,
        pin_memory=pin_memory,
        worker_init_fn=lambda wid: np.random.seed(seed + wid),
    )

    val_loader = DataLoader(
        val_dataset,
        batch_size=MODEL_CONFIG['batch_size'],
        shuffle=False,
        num_workers=_num_workers,
        pin_memory=pin_memory,
    )
    
    # Build model
    logger.info("\nBuilding Hybrid CNN-Transformer model...")
    model = build_model(num_classes=len(DISEASE_CLASSES), pretrained=True)
    
    total_params = sum(p.numel() for p in model.parameters())
    trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    logger.info(f"Model parameters - Total: {total_params:,}, Trainable: {trainable_params:,}")
    
    # Create trainer
    trainer = RetinalDiseaseTrainer(model, device=device, config=MODEL_CONFIG)

    # Compute class weights from training labels and set focal loss
    logger.info("Computing class weights from training labels...")
    class_weights = get_class_weights(train_labels, num_classes=len(DISEASE_CLASSES), device=device)
    trainer.set_class_weights(class_weights)

    # Train
    logger.info("\n" + "="*60)
    logger.info("STARTING TRAINING ON REAL DATA")
    logger.info("="*60)
    trainer.fit(train_loader, val_loader, num_epochs=args.num_epochs)
    
    # Summary
    logger.info("\n" + "="*60)
    logger.info("TRAINING SUMMARY - REAL DATA")
    logger.info("="*60)
    logger.info(f"Dataset: Kaggle Retinal Disease Detection")
    logger.info(f"Train samples: {len(train_dataset)}")
    logger.info(f"Val samples: {len(val_dataset)}")
    logger.info(f"Best validation accuracy: {max(trainer.history['val_accuracy']):.4f}")
    logger.info(f"Final training accuracy: {trainer.history['train_accuracy'][-1]:.4f}")
    logger.info(f"Total epochs trained: {len(trainer.history['train_loss'])}")
    logger.info(f"✓ Best model saved to: {MODELS_DIR / 'best_model.pth'}")
    logger.info(f"✓ Logs saved to: {LOGS_DIR}")
    logger.info("="*60 + "\n")
    
    logger.info("✓ Model is now trained on REAL disease data and ready for accurate predictions!")


if __name__ == '__main__':
    parser = argparse.ArgumentParser(
        description='Train Retinal Disease Detection on REAL Kaggle Data'
    )
    parser.add_argument('--num-epochs', type=int, default=100,
                       help='Number of training epochs')
    parser.add_argument('--force-download', action='store_true',
                       help='Force redownload of dataset')
    
    args = parser.parse_args()
    
    try:
        main(args)
    except KeyboardInterrupt:
        logger.info("Training interrupted by user")
        sys.exit(0)
    except Exception as e:
        logger.error(f"Training failed: {e}", exc_info=True)
        sys.exit(1)
