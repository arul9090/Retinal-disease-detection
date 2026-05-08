#!/usr/bin/env python3
"""
Training script for Retinal Disease Detection using Hybrid CNN-Transformer
Based on research paper: AI-Based Retinal Disease Detection Using Hybrid CNN-Transformer and StyleGAN
"""
import os
import sys
import logging
import argparse
from pathlib import Path
from datetime import datetime

import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader
from torch.optim.lr_scheduler import CosineAnnealingWarmRestarts
from tqdm import tqdm
import numpy as np

# Import custom modules
from ml_backend.models import build_model
from ml_backend.data import create_dummy_dataset
from ml_backend.config import MODEL_CONFIG, DISEASE_CLASSES, MODELS_DIR, LOGS_DIR
from ml_backend.utils import MetricsCalculator, EarlyStopping, save_metrics_plot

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
    """
    Trainer class for Retinal Disease Detection Model
    """
    def __init__(self, model, device='cuda', config=None):
        self.model = model.to(device)
        self.device = device
        self.config = config or MODEL_CONFIG
        
        # Loss function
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
        
        logger.info("Trainer initialized")
    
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
            
            # Progress bar update
            progress_bar.set_postfix({
                'loss': loss.item(),
                'lr': self.optimizer.param_groups[0]['lr']
            })
        
        # Compute epoch metrics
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
                
                progress_bar.set_postfix({'loss': loss.item()})
        
        # Compute epoch metrics
        avg_loss = total_loss / len(val_loader)
        metrics = self.val_metrics.compute()
        
        return avg_loss, metrics
    
    def fit(self, train_loader, val_loader, num_epochs=None):
        """Train the model"""
        num_epochs = num_epochs or self.config['num_epochs']
        
        logger.info(f"Starting training for {num_epochs} epochs")
        
        best_val_acc = 0
        
        for epoch in range(num_epochs):
            logger.info(f"\nEpoch {epoch+1}/{num_epochs}")
            
            # Train
            train_loss, train_metrics = self.train_epoch(train_loader)
            
            # Validate
            val_loss, val_metrics = self.validate(val_loader)
            
            # Update scheduler
            self.scheduler.step()
            
            # Log metrics
            logger.info(
                f"Train - Loss: {train_loss:.4f}, Acc: {train_metrics.get('accuracy', 0):.4f}, "
                f"F1: {train_metrics.get('f1', 0):.4f}"
            )
            logger.info(
                f"Val - Loss: {val_loss:.4f}, Acc: {val_metrics.get('accuracy', 0):.4f}, "
                f"F1: {val_metrics.get('f1', 0):.4f}"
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
                logger.info(f"Saved best model with accuracy: {best_val_acc:.4f}")
        
        logger.info("Training complete!")
        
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
    
    def load_checkpoint(self, path):
        """Load model checkpoint"""
        checkpoint = torch.load(path, map_location=self.device)
        
        self.model.load_state_dict(checkpoint['model_state_dict'])
        self.optimizer.load_state_dict(checkpoint['optimizer_state_dict'])
        self.scheduler.load_state_dict(checkpoint['scheduler_state_dict'])
        self.history = checkpoint['history']
        
        logger.info(f"Checkpoint loaded from {path}")


def main(args):
    """Main training function"""
    
    # Set random seeds for reproducibility
    torch.manual_seed(MODEL_CONFIG['seed'])
    np.random.seed(MODEL_CONFIG['seed'])
    
    device = torch.device('cuda' if torch.cuda.is_available() and MODEL_CONFIG['device'] == 'cuda' else 'cpu')
    logger.info(f"Using device: {device}")
    
    # Build model
    logger.info("Building Hybrid CNN-Transformer model...")
    model = build_model(num_classes=len(DISEASE_CLASSES), pretrained=True)
    
    total_params = sum(p.numel() for p in model.parameters())
    trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    logger.info(f"Model parameters - Total: {total_params:,}, Trainable: {trainable_params:,}")
    
    # Create data loaders
    logger.info("Creating data loaders...")
    train_loader = create_dummy_dataset(
        num_samples=args.num_train_samples,
        image_size=MODEL_CONFIG['image_size'],
        num_classes=len(DISEASE_CLASSES),
        batch_size=MODEL_CONFIG['batch_size'],
    )
    
    val_loader = create_dummy_dataset(
        num_samples=args.num_val_samples,
        image_size=MODEL_CONFIG['image_size'],
        num_classes=len(DISEASE_CLASSES),
        batch_size=MODEL_CONFIG['batch_size'],
    )
    
    logger.info(f"Train samples: {args.num_train_samples}, Val samples: {args.num_val_samples}")
    
    # Create trainer
    trainer = RetinalDiseaseTrainer(model, device=device, config=MODEL_CONFIG)
    
    # Train
    trainer.fit(train_loader, val_loader, num_epochs=args.num_epochs)
    
    logger.info("\n" + "="*50)
    logger.info("Training Summary")
    logger.info("="*50)
    logger.info(f"Best validation accuracy: {max(trainer.history['val_accuracy']):.4f}")
    logger.info(f"Final training accuracy: {trainer.history['train_accuracy'][-1]:.4f}")
    logger.info(f"Total epochs: {len(trainer.history['train_loss'])}")
    logger.info(f"Model saved to: {MODELS_DIR / 'best_model.pth'}")
    logger.info("="*50 + "\n")


if __name__ == '__main__':
    parser = argparse.ArgumentParser(
        description='Train Retinal Disease Detection Model'
    )
    parser.add_argument('--num-epochs', type=int, default=50,
                       help='Number of training epochs')
    parser.add_argument('--num-train-samples', type=int, default=200,
                       help='Number of training samples (for demo)')
    parser.add_argument('--num-val-samples', type=int, default=50,
                       help='Number of validation samples (for demo)')
    parser.add_argument('--batch-size', type=int, default=32,
                       help='Batch size')
    
    args = parser.parse_args()
    
    try:
        main(args)
    except KeyboardInterrupt:
        logger.info("Training interrupted by user")
        sys.exit(0)
    except Exception as e:
        logger.error(f"Training failed: {e}", exc_info=True)
        sys.exit(1)
