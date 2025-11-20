import os
import numpy as np
import torch
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.manifold import TSNE
from tqdm import tqdm


def plot_confusion_matrix(conf_matrix, class_names, output_dir, logger, title='Confusion Matrix'):
    
    plt.figure(figsize=(10, 8))

    conf_matrix_norm = conf_matrix.astype('float') / conf_matrix.sum(axis=1)[:, np.newaxis]
    sns.heatmap(conf_matrix_norm, annot=True, fmt='.2f', cmap='Blues',
                xticklabels=class_names, yticklabels=class_names,
                cbar_kws={'label': 'Normalized Count'})
    
    plt.title(title, fontsize=14, pad=20)
    plt.ylabel('True Label', fontsize=12)
    plt.xlabel('Predicted Label', fontsize=12)
    plt.xticks(rotation=45, ha='right')
    plt.yticks(rotation=0)
    
    plt.tight_layout()
    save_path = os.path.join(output_dir, 'confusion_matrix.png')
    plt.savefig(save_path, dpi=300, bbox_inches='tight')
    plt.close()
    
    logger.info(f"Confusion matrix saved to {save_path}")

def plot_per_class_accuracy(per_class_acc, output_dir, logger, title='Per-Class Accuracy'):
    plt.figure(figsize=(10, 8))

    classes = list(per_class_acc.keys())
    accuracies = list(per_class_acc.values())

    bars = plt.bar(classes, accuracies, color='blue', edgecolor='black', linewidth=1.2)
    plt.xlabel('Classes', fontsize=12)
    plt.ylabel('Accuracy (%)', fontsize=12)
    plt.title(title, fontsize=14)
    plt.xticks(range(len(classes)), classes, rotation=45, ha='right')
    plt.ylim(0, 105)
    plt.grid(True, alpha=0.3, axis='y')
    
    # Add value labels on bars
    for i, (bar, acc) in enumerate(zip(bars, accuracies)):
        plt.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 1,
                f'{acc:.1f}%', ha='center', va='bottom', fontsize=10)
    
    plt.tight_layout()
    save_path = os.path.join(output_dir, 'per_class_accuracy.png')
    plt.savefig(save_path, dpi=300, bbox_inches='tight')
    plt.close()
    
    logger.info(f"Per-class accuracy plot saved to {save_path}")

def plot_training_curves(results_log, output_dir, logger):
    epochs = [r['epoch'] for r in results_log]
    train_acc = [r['train_balanced_acc'] for r in results_log]
    test_acc = [r['target_test_balanced_acc'] for r in results_log]
    train_loss = [r['train_loss'] for r in results_log]
    
    fig, axes = plt.subplots(1, 2, figsize=(14, 5))
    
    # Plot balanced accuracy
    axes[0].plot(epochs, train_acc, 'b-', label='Train Balanced Acc', linewidth=2)
    axes[0].plot(epochs, test_acc, 'r-', label='Test Balanced Acc', linewidth=2)
    axes[0].set_xlabel('Epoch', fontsize=12)
    axes[0].set_ylabel('Balanced Accuracy (%)', fontsize=12)
    axes[0].set_title('Training Progress - Balanced Accuracy', fontsize=14)
    axes[0].legend(fontsize=11)
    axes[0].grid(True, alpha=0.3)
    
    # Plot training loss
    axes[1].plot(epochs, train_loss, 'g-', linewidth=2)
    axes[1].set_xlabel('Epoch', fontsize=12)
    axes[1].set_ylabel('Loss', fontsize=12)
    axes[1].set_title('Training Loss', fontsize=14)
    axes[1].grid(True, alpha=0.3)
    
    plt.tight_layout()
    save_path = os.path.join(output_dir, 'training_curves.png')
    plt.savefig(save_path, dpi=300, bbox_inches='tight')
    plt.close()
    
    logger.info(f"Training curves saved to {save_path}")

def plot_branch_training_curves(results_log, output_dir, logger):
    """
    Plot branch-specific training curves for CNN and ViT
    
    Args:
        results_log: List of dicts with keys: 'epoch', 'cnn_bal_acc', 'vit_bal_acc', 
                     'cnn_loss', 'vit_loss', 'cnn_train_bal_acc', 'vit_train_bal_acc'
    """
    epochs = [r['epoch'] for r in results_log]
    
    # Test balanced accuracy
    cnn_test_acc = [r['cnn_bal_acc'] for r in results_log]
    vit_test_acc = [r['vit_bal_acc'] for r in results_log]
    
    # Losses
    cnn_losses = [r['cnn_loss'] for r in results_log]
    vit_losses = [r['vit_loss'] for r in results_log]
    
    # Train balanced accuracy (if available)
    cnn_train_acc = [r.get('cnn_train_bal_acc', 0) for r in results_log]
    vit_train_acc = [r.get('vit_train_bal_acc', 0) for r in results_log]
    
    # Create figure with 3 subplots
    fig, axes = plt.subplots(1, 3, figsize=(18, 5))
    
    # Plot 1: Test Balanced Accuracy
    axes[0].plot(epochs, cnn_test_acc, 'b-', label='CNN Branch', marker='o', linewidth=2)
    axes[0].plot(epochs, vit_test_acc, 'r-', label='ViT Branch', marker='s', linewidth=2)
    axes[0].set_xlabel('Training Step', fontsize=12)
    axes[0].set_ylabel('Balanced Accuracy (%)', fontsize=12)
    axes[0].set_title('Test Balanced Accuracy', fontsize=14, fontweight='bold')
    axes[0].legend(fontsize=11)
    axes[0].grid(True, alpha=0.3)
    
    # Plot 2: Training Losses
    axes[1].plot(epochs, cnn_losses, 'b-', label='CNN Loss', marker='o', linewidth=2)
    axes[1].plot(epochs, vit_losses, 'r-', label='ViT Loss', marker='s', linewidth=2)
    axes[1].set_xlabel('Training Step', fontsize=12)
    axes[1].set_ylabel('Loss', fontsize=12)
    axes[1].set_title('Training Losses', fontsize=14, fontweight='bold')
    axes[1].legend(fontsize=11)
    axes[1].grid(True, alpha=0.3)
    
    # Plot 3: Train Balanced Accuracy (optional - only if data exists)
    if any(cnn_train_acc) and any(vit_train_acc):
        axes[2].plot(epochs, cnn_train_acc, 'b-', label='CNN Branch', marker='o', linewidth=2)
        axes[2].plot(epochs, vit_train_acc, 'r-', label='ViT Branch', marker='s', linewidth=2)
        axes[2].set_xlabel('Training Step', fontsize=12)
        axes[2].set_ylabel('Balanced Accuracy (%)', fontsize=12)
        axes[2].set_title('Source Train Balanced Accuracy', fontsize=14, fontweight='bold')
        axes[2].legend(fontsize=11)
        axes[2].grid(True, alpha=0.3)
    else:
        axes[2].text(0.5, 0.5, 'Train accuracy not available', 
                    ha='center', va='center', fontsize=12, transform=axes[2].transAxes)
        axes[2].set_title('Source Train Balanced Accuracy', fontsize=14, fontweight='bold')
    
    plt.tight_layout()
    save_path = os.path.join(output_dir, 'branch_training_curves.png')
    plt.savefig(save_path, dpi=300, bbox_inches='tight')
    plt.close()
    
    logger.info(f"Branch-specific training curves saved to {save_path}")


def save_analysis_results(source_features, source_labels,
                          target_features, target_labels_true,
                          target_labels_pred, save_path):
    """Save all analysis data"""
    np.savez(save_path,
             source_features=source_features,
             source_labels=source_labels,
             target_features=target_features,
             target_labels_true=target_labels_true,
             target_labels_pred=target_labels_pred)
    print(f"Analysis results saved to {save_path}")


def load_analysis_results(load_path):
    """Load saved analysis data"""
    data = np.load(load_path)
    return (data['source_features'], data['source_labels'],
            data['target_features'], data['target_labels_true'],
            data['target_labels_pred'])
