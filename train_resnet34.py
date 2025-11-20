import argparse
import logging
import os
import torch
import warnings
import numpy as np
import torch.nn as nn
import torch.optim as optim
from datetime import datetime
from sklearn.metrics import balanced_accuracy_score, confusion_matrix
from torch.utils.data import Dataset, DataLoader
from torchvision import transforms
from tqdm import tqdm
from utils import loss
from utils.generate_plots import plot_confusion_matrix, plot_per_class_accuracy, plot_training_curves
from model.resnet import resnet34
from utils.utils import build_config, set_seed
from PIL import Image


 # mapping the index as in preprocess_wafer_map.py
CLASS_NAMES = ['Center', 'Donut', 'Edge-Loc', 'Edge-Ring', 'Loc', 'Scratch', 'Normal']
NUM_CLASSES = len(CLASS_NAMES)
    

def argument_parser():
    parser = argparse.ArgumentParser(description='Train ResNet Model')
    parser.add_argument('--cfg', type=str, default='./configs/wafer_resnet_train.yaml', help='Path to the config file')
    return parser.parse_args()

def setup_logging(logs_dir):
    log_file = os.path.join(logs_dir, f"resnet34_{datetime.now().strftime('%Y%m%d_%H%M%S')}.log")
    # Create logger
    logger = logging.getLogger('ReNet34Baseline')
    logger.setLevel(logging.INFO)
    
    # Create file handler
    file_handler = logging.FileHandler(log_file)
    file_handler.setLevel(logging.INFO)
    
    # Create console handler
    console_handler = logging.StreamHandler()
    console_handler.setLevel(logging.INFO)
    
    # Create formatter
    formatter = logging.Formatter('%(asctime)s - %(name)s - %(levelname)s - %(message)s')
    file_handler.setFormatter(formatter)
    console_handler.setFormatter(formatter)
    
    # Add handlers to logger
    logger.addHandler(file_handler)
    logger.addHandler(console_handler)

    logger.info(f"Logging initialized. Log file: {log_file}")
    return logger

class WaferDataset(Dataset):
    def __init__(self, data_root, data_path, transform=None):
        """
        Args:
            data_root: Root directory (e.g., './dataset')
            data_path: Path to txt file with image paths and labels
            transform: Transforms to apply
        """
        self.data_root = data_root
        self.data_path = data_path
        self.transform = transform
        self.samples = self._load_samples()
    
    def _load_samples(self):
        samples = []
        with open(self.data_path, 'r') as f:
            for line in f:
                img_path, label = line.strip().split()
                samples.append((img_path, int(label)))
        return samples
    
    def _rgb_loader(self, path):
        with open(path, 'rb') as f:
            with Image.open(f) as img:
                return img.convert('RGB')
    
    def __len__(self):
        return len(self.samples)
    
    def __getitem__(self, idx):
        img_path, label = self.samples[idx]
        
        full_path = os.path.join(self.data_root, img_path) if not os.path.isabs(img_path) else img_path
        image = self._rgb_loader(full_path)
        
        if self.transform:
            image = self.transform(image)
        
        return image, label

def get_transforms(resize_size=224, crop_size=224):
    mean = [0.485, 0.456, 0.406]
    std = [0.229, 0.224, 0.225]
    transform = transforms.Compose([
        transforms.Resize(resize_size),
        transforms.CenterCrop(crop_size),
        transforms.ToTensor(),
        transforms.Normalize(mean=mean, std=std)
    ])
    return transform

def load_data(config_data):
    data_root = config_data['data_root']  # Root directory
    data_label = config_data['data_label']  # Directory with txt files
    source_name = config_data['source']['name']
    target_name = config_data['target']['name']
    target_shot = config_data.get('target_shot', 3)
    source_batch_size = config_data['source'].get('batch_size', 32)
    target_batch_size = config_data['target'].get('batch_size', 32)
    
    # File paths
    source_file = os.path.join(data_label, f'labeled_source_images_{source_name}.txt')
    target_test_file = os.path.join(data_label, f'unlabeled_target_images_{target_name}_{target_shot}.txt')
    
    # Get transforms
    train_transform = get_transforms()
    test_transform = get_transforms()
    
    # Create datasets
    source_dataset = WaferDataset(data_root, source_file, transform=train_transform)
    target_test_dataset = WaferDataset(data_root, target_test_file, transform=test_transform)
    
    # Create dataloaders
    source_loader = DataLoader(source_dataset, batch_size=source_batch_size, 
                               shuffle=True, num_workers=0, pin_memory=True)
    target_test_loader = DataLoader(target_test_dataset, batch_size=target_batch_size,
                                    shuffle=False, num_workers=0, pin_memory=True)
    
    return {
        'source': source_loader,
        'target_test': target_test_loader,
        'source_dataset': source_dataset,
        'target_test_dataset': target_test_dataset
    }

class TraditionalResNet34(nn.Module):
    """
    Traditional ResNet34 with built-in classifier (no separate MLP)
    """
    def __init__(self, num_classes=NUM_CLASSES, pretrained=True):
        super(TraditionalResNet34, self).__init__()
        
        # Load pretrained ResNet34 backbone
        self.resnet = resnet34(pretrained=pretrained, inc=1000)
        
        # Replace the final FC layer to match our number of classes
        # ResNet34 outputs 512-dim features before the FC layer
        self.resnet.fc = nn.Linear(512, num_classes)
        
    def forward(self, x):
        return self.resnet(x)


def train_epoch(model, dataloader, optimizer, criterion, device, logger):
    model.train()
    
    total_loss = 0.0
    all_labels = []
    all_preds = []
    
    pbar = tqdm(dataloader, desc="Training", leave=False)
    for data, labels in pbar:
        data, labels = data.to(device), labels.to(device)
        
        optimizer.zero_grad()
        
        # Forward pass
        outputs = model(data)
        loss = criterion(outputs, labels)
        
        # Backward pass
        loss.backward()
        optimizer.step()
        
        # Statistics
        total_loss += loss.item()
        _, predicted = outputs.max(1)
        
        all_labels.extend(labels.cpu().numpy())
        all_preds.extend(predicted.cpu().numpy())
        
        # to prevent the early epoch warnings where some classes may not be presented in true labels
        with warnings.catch_warnings():
            warnings.filterwarnings('ignore', category=UserWarning, 
                                  message='y_pred contains classes not in y_true')
            running_bal_acc = balanced_accuracy_score(all_labels, all_preds) * 100
        
        pbar.set_postfix({'loss': f'{loss.item():.4f}', 
                         'bal_acc': f'{running_bal_acc:.2f}%'})

    avg_loss = total_loss / len(dataloader)
    balanced_accuracy = balanced_accuracy_score(all_labels, all_preds) * 100

    logger.info(f"Training - Loss: {avg_loss:.4f}, Balanced Accuracy: {balanced_accuracy:.2f}%")

    return avg_loss, balanced_accuracy


def evaluate(model, dataloader, device, class_names, desc="Evaluating", logger=None):
    model.eval()
    
    all_preds = []
    all_labels = []
    correct = 0
    total = 0
    
    pbar = tqdm(dataloader, desc=desc, leave=False)
    with torch.no_grad():
        for data, labels in pbar:
            data, labels = data.to(device), labels.to(device)
            
            outputs = model(data)
            _, predicted = outputs.max(1)

            total += labels.size(0)
            correct += predicted.eq(labels).sum().item()
            
            all_labels.extend(labels.cpu().numpy())
            all_preds.extend(predicted.cpu().numpy())

            with warnings.catch_warnings():
                warnings.filterwarnings('ignore', category=UserWarning, 
                                      message='y_pred contains classes not in y_true')
                running_bal_acc = balanced_accuracy_score(all_labels, all_preds) * 100

            pbar.set_postfix({'all_acc': f'{100.*correct/total:.2f}%', 
                             'bal_acc': f'{running_bal_acc:.2f}%'})

    all_labels = np.array(all_labels)
    all_preds = np.array(all_preds)
    balanced_acc = balanced_accuracy_score(all_labels, all_preds) * 100
    accuracy = 100. * correct / total
    
    per_class_acc = {}
    for class_idx, class_name in enumerate(class_names):
        mask = all_labels == class_idx
        if mask.sum() > 0:
            class_acc = (all_preds[mask] == all_labels[mask]).sum() / mask.sum() * 100
            per_class_acc[class_name] = class_acc
        else:
            per_class_acc[class_name] = 0.0
    
    conf_matrix = confusion_matrix(all_labels, all_preds)
    
    if logger:
        logger.info(f"{desc} - Overall Accuracy: {accuracy:.2f}%")
        logger.info(f"{desc} - Balanced Accuracy: {balanced_acc:.2f}%")
        logger.info(f"{desc} - Per Class Accuracy:")
        for class_name, acc in per_class_acc.items():
            logger.info(f"  {class_name}: {acc:.2f}%")
    
    return {
        "balanced_acc": balanced_acc,
        "per_class_acc": per_class_acc,
        "confusion_matrix": conf_matrix,
        "all_preds": all_preds,
        "all_labels": all_labels
    }

def compute_class_weights(dataset, num_classes=NUM_CLASSES, device = "cuda"):
    all_labels = torch.tensor([label for _, label in dataset])
    class_counts = torch.bincount(all_labels, minlength=num_classes).float()

    # use inverse frequency as weights
    class_weights = 1.0 / (class_counts + 1e-6) # avoid division by zero
    # normalize to num_classes
    class_weights = class_weights / class_weights.sum() * num_classes  # normalize to num_classes
    return class_weights.to(device)

def main():
    args = argument_parser()
    config = build_config(args.cfg)

    source = config['dataset']['source']['name']
    target = config['dataset']['target']['name']
    output_log_name = config['output_name'] + f"_{source}to{target}"
    os.makedirs(os.path.join("logs", output_log_name), exist_ok=True)
    logger = setup_logging(os.path.join("logs", output_log_name))

    device = config['DEVICE']
    set_seed(config["seed"])
    output_dir = os.path.join(config['output_path'], output_log_name)
    os.makedirs(output_dir, exist_ok=True)
    logger.info(f"ResNet34 Baseline for {source} to {target}")
    logger.info(f"Using device: {device}")
    logger.info(f"Output result directory: {output_dir}")

    # Load data
    config_data = config["dataset"]
    logger.info("Loading data...")
    data_loaders = load_data(config_data)

    source_train_loader = data_loaders['source']
    target_test_loader = data_loaders['target_test']
    
    logger.info(f"Source training samples: {len(data_loaders['source_dataset'])}")
    logger.info(f"Target test samples: {len(data_loaders['target_test_dataset'])}")

    # Initialize traditional ResNet34 model
    logger.info("Initializing Traditional ResNet34 with built-in classifier...")
    model = TraditionalResNet34(num_classes=NUM_CLASSES, pretrained=True).to(device)
    # Count parameters
    total_params = sum(p.numel() for p in model.parameters())
    logger.info(f"Total parameters: {total_params:,}")
    
    # Loss and optimizer
    class_weights = compute_class_weights(data_loaders['source_dataset'], num_classes=NUM_CLASSES, device=device)
    criterion = nn.CrossEntropyLoss(weight=class_weights)
    optimizer = optim.SGD(model.parameters(), lr=config['optimizer']['lr_cnn'], 
                         momentum=0.9, weight_decay=0.0005, nesterov=True)
    
    # Learning rate scheduler
    scheduler = optim.lr_scheduler.StepLR(optimizer, step_size=30, gamma=0.5)

    logger.info("Starting Training...")

    best_target_acc = 0.0
    best_epoch = 0
    results_log = []
    iterations = config['iterations']
    
    for epoch in range(1, iterations + 1):
        logger.info("")
        logger.info(f"Epoch [{epoch}/{iterations}]")
        logger.info("-" * 80)
        
        # Train
        train_loss, train_balanced_acc = train_epoch(model, source_train_loader, 
                                           optimizer, criterion, device, logger)
        
        # Test periodically
        if epoch % config['test_interval'] == 0 or epoch == iterations:
            eval_results = evaluate(model, target_test_loader, device, CLASS_NAMES, "Target Test", logger)
            
            target_test_balanced_acc = eval_results['balanced_acc']
            # Log results
            log_entry = {
                'epoch': epoch,
                'train_loss': train_loss,
                'train_balanced_acc': train_balanced_acc,
                'target_test_balanced_acc': target_test_balanced_acc,
                'per_class_acc': eval_results['per_class_acc']
            }
            results_log.append(log_entry)
            
            # Save best model
            if target_test_balanced_acc > best_target_acc:
                best_target_acc = target_test_balanced_acc
                best_epoch = epoch
                
                checkpoint = {
                    'epoch': epoch,
                    'model_state_dict': model.state_dict(),
                    'optimizer_state_dict': optimizer.state_dict(),
                    'target_test_balanced_acc': target_test_balanced_acc,
                    'per_class_acc': eval_results['per_class_acc'],
                    'confusion_matrix': eval_results['confusion_matrix']
                }
                
                torch.save(checkpoint, os.path.join(output_dir, 'best_model.pth'))
                logger.info(f"*** New best model saved! Best Target Test Acc: {best_target_acc:.2f}% ***")
        
        # Step scheduler
        scheduler.step()
        current_lr = optimizer.param_groups[0]['lr']
        logger.info(f"Learning Rate: {current_lr:.6f}")
    
    # Final evaluation
    logger.info("")
    logger.info("=" * 50)
    logger.info("Training Complete!")
    logger.info("=" * 50)
    logger.info(f"Best Target Test Accuracy: {best_target_acc:.2f}% (Epoch {best_epoch})")
    
    # Load best model for plotting
    logger.info("Loading best model for final evaluation...")
    checkpoint = torch.load(os.path.join(output_dir, 'best_model.pth'))
    model.load_state_dict(checkpoint['model_state_dict'])
    
    final_eval_results = evaluate(
        model, target_test_loader, device, CLASS_NAMES,
        "Final Target Test", logger
    )
    logger.info(f"Final Target Test Accuracy: {final_eval_results['balanced_acc']:.2f}%")

    # Generate plots
    logger.info("\nGenerating plots...")
    logger.info("-" * 50)
    
    plot_output_dir = os.path.join("logs", output_log_name)
    # 1. Training curves
    plot_training_curves(results_log, plot_output_dir, logger)

    # 2. Confusion matrix
    plot_confusion_matrix(
        final_eval_results['confusion_matrix'],
        CLASS_NAMES,
        plot_output_dir,
        logger,
        title=f"Confusion Matrix - {source} to {target}"
    )
    
    # 3. Per-class accuracy
    plot_per_class_accuracy(
        final_eval_results['per_class_acc'],
        plot_output_dir,
        logger
    )
    
    logger.info("\nAll plots saved successfully!")
    logger.info("=" * 50)




if __name__ == "__main__":
    main()