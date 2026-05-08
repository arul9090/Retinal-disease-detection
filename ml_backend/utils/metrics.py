"""
Evaluation metrics and utilities
"""
import torch
import numpy as np
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score, f1_score,
    roc_auc_score, roc_curve, confusion_matrix, classification_report
)
import matplotlib.pyplot as plt
import seaborn as sns
from pathlib import Path


class MetricsCalculator:
    """Calculate and track training metrics"""
    
    def __init__(self):
        self.reset()
    
    def reset(self):
        self.y_true = []
        self.y_pred = []
        self.y_logits = []
    
    def update(self, logits, targets):
        """Update metrics with batch predictions"""
        probs = torch.softmax(logits, dim=1)
        predictions = torch.argmax(probs, dim=1)
        
        self.y_logits.extend(probs.detach().cpu().numpy())
        self.y_pred.extend(predictions.detach().cpu().numpy())
        self.y_true.extend(targets.detach().cpu().numpy())
    
    def compute(self):
        """Compute all metrics"""
        if len(self.y_true) == 0:
            return {}
        
        y_true = np.array(self.y_true)
        y_pred = np.array(self.y_pred)
        y_logits = np.array(self.y_logits)
        
        metrics = {
            'accuracy': accuracy_score(y_true, y_pred),
            'precision': precision_score(y_true, y_pred, average='weighted', zero_division=0),
            'recall': recall_score(y_true, y_pred, average='weighted', zero_division=0),
            'f1': f1_score(y_true, y_pred, average='weighted', zero_division=0),
        }
        
        # ROC-AUC (one-vs-rest for multiclass)
        try:
            if len(np.unique(y_true)) > 1:
                metrics['roc_auc'] = roc_auc_score(y_true, y_logits, average='weighted', multi_class='ovr')
            else:
                metrics['roc_auc'] = 0.0
        except:
            metrics['roc_auc'] = 0.0
        
        return metrics
    
    def get_classification_report(self, disease_names=None):
        """Get detailed classification report"""
        y_true = np.array(self.y_true)
        y_pred = np.array(self.y_pred)
        
        return classification_report(y_true, y_pred, target_names=disease_names)
    
    def get_confusion_matrix(self):
        """Get confusion matrix"""
        y_true = np.array(self.y_true)
        y_pred = np.array(self.y_pred)
        
        return confusion_matrix(y_true, y_pred)
    
    def plot_confusion_matrix(self, disease_names, save_path=None):
        """Plot and save confusion matrix"""
        cm = self.get_confusion_matrix()
        
        plt.figure(figsize=(12, 10))
        sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', 
                    xticklabels=disease_names,
                    yticklabels=disease_names)
        plt.title('Confusion Matrix')
        plt.xlabel('Predicted')
        plt.ylabel('True')
        plt.tight_layout()
        
        if save_path:
            plt.savefig(save_path, dpi=300, bbox_inches='tight')
        
        return plt
    
    def plot_roc_curves(self, disease_names, save_path=None):
        """Plot ROC curves for each class"""
        y_true = np.array(self.y_true)
        y_logits = np.array(self.y_logits)
        
        n_classes = y_logits.shape[1]
        
        plt.figure(figsize=(10, 8))
        
        for i in range(n_classes):
            # One-vs-rest ROC
            y_true_binary = (y_true == i).astype(int)
            
            if len(np.unique(y_true_binary)) > 1:
                fpr, tpr, _ = roc_curve(y_true_binary, y_logits[:, i])
                auc = roc_auc_score(y_true_binary, y_logits[:, i])
                plt.plot(fpr, tpr, label=f'{disease_names[i]} (AUC = {auc:.3f})')
        
        plt.plot([0, 1], [0, 1], 'k--', label='Random Classifier')
        plt.xlim([0.0, 1.0])
        plt.ylim([0.0, 1.05])
        plt.xlabel('False Positive Rate')
        plt.ylabel('True Positive Rate')
        plt.title('ROC Curves - One-vs-Rest')
        plt.legend(loc='lower right')
        plt.grid(alpha=0.3)
        plt.tight_layout()
        
        if save_path:
            plt.savefig(save_path, dpi=300, bbox_inches='tight')
        
        return plt


class EarlyStopping:
    """Early stopping to prevent overfitting"""
    
    def __init__(self, patience=10, min_delta=0.001, mode='min'):
        self.patience = patience
        self.min_delta = min_delta
        self.mode = mode
        self.counter = 0
        self.best_score = None
        self.early_stop = False
    
    def __call__(self, val_loss):
        if self.best_score is None:
            self.best_score = val_loss
        elif self._is_improvement(val_loss):
            self.best_score = val_loss
            self.counter = 0
        else:
            self.counter += 1
            if self.counter >= self.patience:
                self.early_stop = True
    
    def _is_improvement(self, current_score):
        if self.mode == 'min':
            return current_score < (self.best_score - self.min_delta)
        else:
            return current_score > (self.best_score + self.min_delta)


def save_metrics_plot(metrics_history, save_dir):
    """Save training metrics plots"""
    save_dir = Path(save_dir)
    save_dir.mkdir(parents=True, exist_ok=True)
    
    # Accuracy plot
    plt.figure(figsize=(10, 6))
    plt.plot(metrics_history['train_accuracy'], label='Train', marker='o')
    plt.plot(metrics_history['val_accuracy'], label='Val', marker='s')
    plt.xlabel('Epoch')
    plt.ylabel('Accuracy')
    plt.title('Training vs Validation Accuracy')
    plt.legend()
    plt.grid(alpha=0.3)
    plt.tight_layout()
    plt.savefig(save_dir / 'accuracy.png', dpi=300)
    plt.close()
    
    # Loss plot
    plt.figure(figsize=(10, 6))
    plt.plot(metrics_history['train_loss'], label='Train', marker='o')
    plt.plot(metrics_history['val_loss'], label='Val', marker='s')
    plt.xlabel('Epoch')
    plt.ylabel('Loss')
    plt.title('Training vs Validation Loss')
    plt.legend()
    plt.grid(alpha=0.3)
    plt.tight_layout()
    plt.savefig(save_dir / 'loss.png', dpi=300)
    plt.close()
    
    # F1 plot
    plt.figure(figsize=(10, 6))
    plt.plot(metrics_history['train_f1'], label='Train', marker='o')
    plt.plot(metrics_history['val_f1'], label='Val', marker='s')
    plt.xlabel('Epoch')
    plt.ylabel('F1 Score')
    plt.title('Training vs Validation F1 Score')
    plt.legend()
    plt.grid(alpha=0.3)
    plt.tight_layout()
    plt.savefig(save_dir / 'f1.png', dpi=300)
    plt.close()
