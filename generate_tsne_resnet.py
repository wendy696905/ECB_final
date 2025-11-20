"""
Generate t-SNE plots from saved ResNet34 model without re-running training.

Creates three t-SNE plots:
1. Source domain samples (all classes, colored by class)
2. Target domain samples (all classes, colored by class)
3. Both domains (colored by domain: source vs target)

Usage:
    python generate_tsne_resnet34.py --config configs/wafer_resnet_train.yaml --model_path results/resnet34_baseline_mixedwm38_wm811k/best_model.pth
"""

import argparse
import os
import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from sklearn.manifold import TSNE
import matplotlib.pyplot as plt
from tqdm import tqdm

from model.resnet import resnet34
from utils.dataloader import ImageList
from utils import preprocess
from utils.utils import build_config, set_seed, load_config


CLASS_NAMES = ['Center', 'Donut', 'Edge-Loc', 'Edge-Ring', 'Loc', 'Scratch', 'Normal']


class TraditionalResNet34(nn.Module):
    """Traditional ResNet34 with built-in classifier"""
    def __init__(self, num_classes=7, pretrained=True):
        super(TraditionalResNet34, self).__init__()
        self.resnet = resnet34(pretrained=pretrained, inc=1000)
        self.resnet.fc = nn.Linear(512, num_classes)
    
    def forward(self, x):
        return self.resnet(x)
    
    def get_features(self, x):
        """Extract features before the final FC layer"""
        x = self.resnet.conv1(x)
        x = self.resnet.bn1(x)
        x = self.resnet.relu(x)
        x = self.resnet.maxpool(x)
        
        x = self.resnet.layer1(x)
        x = self.resnet.layer2(x)
        x = self.resnet.layer3(x)
        x = self.resnet.layer4(x)
        
        x = self.resnet.avgpool(x)
        x = torch.flatten(x, 1)
        return x


def extract_features(model, data_loader, device):
    """Extract features from the model"""
    model.eval()
    
    all_features = []
    all_labels = []
    
    with torch.no_grad():
        for batch in tqdm(data_loader, desc='Extracting features'):
            inputs = batch['img_1'].to(device)
            labels = batch['target']
            
            # Extract features before the final FC layer
            features = model.get_features(inputs)
            
            all_features.append(features.cpu().numpy())
            all_labels.append(labels.numpy())
    
    all_features = np.concatenate(all_features, axis=0)
    all_labels = np.concatenate(all_labels, axis=0)
    
    return all_features, all_labels


def scale_to_01_range(x):
    """Scale array to [0, 1] range"""
    value_range = (np.max(x) - np.min(x))
    starts_from_zero = x - np.min(x)
    return starts_from_zero / value_range


def plot_tsne_source_only(tsne_features, labels, class_names, output_path):
    """Plot t-SNE for source domain only (colored by class)"""
    unique_classes = np.unique(labels)
    colors = ['green', 'blue', 'red', 'orange', 'purple', 'yellow', 'cyan']
    
    plt.figure(figsize=(12, 10))
    
    x = scale_to_01_range(tsne_features[:, 0])
    y = scale_to_01_range(tsne_features[:, 1])
    
    for class_id in unique_classes:
        if class_id >= len(class_names):
            continue
        
        class_mask = labels == class_id
        color_idx = class_id % len(colors)
        
        plt.scatter(
            x[class_mask],
            y[class_mask],
            c=colors[color_idx],
            label=class_names[class_id],
            marker='o',
            alpha=0.6,
            s=50
        )
    
    plt.legend(loc='best', fontsize=10)
    plt.title('t-SNE Visualization - Source Domain (All Classes)', fontsize=14, fontweight='bold')
    plt.xlabel('t-SNE Dimension 1', fontsize=12)
    plt.ylabel('t-SNE Dimension 2', fontsize=12)
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig(output_path, dpi=300, bbox_inches='tight')
    plt.close()
    print(f"[INFO] Saved: {output_path}")


def plot_tsne_target_only(tsne_features, labels, class_names, output_path):
    """Plot t-SNE for target domain only (colored by class)"""
    unique_classes = np.unique(labels)
    colors = ['green', 'blue', 'red', 'orange', 'purple', 'yellow', 'cyan']
    
    plt.figure(figsize=(12, 10))
    
    x = scale_to_01_range(tsne_features[:, 0])
    y = scale_to_01_range(tsne_features[:, 1])
    
    for class_id in unique_classes:
        if class_id >= len(class_names):
            continue
        
        class_mask = labels == class_id
        color_idx = class_id % len(colors)
        
        plt.scatter(
            x[class_mask],
            y[class_mask],
            c=colors[color_idx],
            label=class_names[class_id],
            marker='s',
            alpha=0.6,
            s=50
        )
    
    plt.legend(loc='best', fontsize=10)
    plt.title('t-SNE Visualization - Target Domain (All Classes)', fontsize=14, fontweight='bold')
    plt.xlabel('t-SNE Dimension 1', fontsize=12)
    plt.ylabel('t-SNE Dimension 2', fontsize=12)
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig(output_path, dpi=300, bbox_inches='tight')
    plt.close()
    print(f"[INFO] Saved: {output_path}")


def plot_tsne_both_domains(tsne_features, domain_labels, output_path):
    """Plot t-SNE for both domains (colored by domain)"""
    plt.figure(figsize=(12, 10))
    
    x = scale_to_01_range(tsne_features[:, 0])
    y = scale_to_01_range(tsne_features[:, 1])
    
    source_mask = domain_labels == 0
    target_mask = domain_labels == 1
    
    if np.any(source_mask):
        plt.scatter(
            x[source_mask],
            y[source_mask],
            c='red',
            label='Source Domain',
            marker='o',
            alpha=0.5,
            s=50
        )
    
    if np.any(target_mask):
        plt.scatter(
            x[target_mask],
            y[target_mask],
            c='blue',
            label='Target Domain',
            marker='s',
            alpha=0.5,
            s=50
        )
    
    plt.legend(loc='best', fontsize=12)
    plt.title('t-SNE Visualization - Source vs Target Domains', fontsize=14, fontweight='bold')
    plt.xlabel('t-SNE Dimension 1', fontsize=12)
    plt.ylabel('t-SNE Dimension 2', fontsize=12)
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig(output_path, dpi=300, bbox_inches='tight')
    plt.close()
    print(f"[INFO] Saved: {output_path}")


def load_data(config, prep_params):
    """Load source and target datasets"""
    config_data = config["dataset"]
    data_root = config_data["data_root"]
    data_label = config_data["data_label"]
    
    source_name = config_data["source"]["name"]
    target_name = config_data["target"]["name"]
    
    # Construct file paths
    source_data_file = os.path.join(data_label, f"labeled_source_images_{source_name}.txt")
    target_data_file_test = os.path.join(data_label, f"unlabeled_target_images_{target_name}_{config_data['target_shot']}.txt")
    
    print(f"[INFO] Loading data:")
    print(f"  Source: {source_data_file}")
    print(f"  Target: {target_data_file_test}")
    
    # Create transforms
    transform = preprocess.image_test(
        resize_size=prep_params["resize_size"],
        crop_size=prep_params["crop_size"]
    )
    
    # Create datasets
    source_dataset = ImageList(
        data_root=data_root,
        data_path=source_data_file,
        transform_w=transform,
        use_cgct_mask=config_data.get("use_cgct_mask", False)
    )
    
    target_dataset = ImageList(
        data_root=data_root,
        data_path=target_data_file_test,
        transform_w=transform,
        use_cgct_mask=config_data.get("use_cgct_mask", False)
    )
    
    # Create data loaders
    batch_size = 64
    source_loader = DataLoader(
        dataset=source_dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=0,
        pin_memory=True
    )
    
    target_loader = DataLoader(
        dataset=target_dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=0,
        pin_memory=True
    )
    
    print(f"  Source samples: {len(source_dataset)}")
    print(f"  Target samples: {len(target_dataset)}")
    
    return source_loader, target_loader


def main(args):
    print("=" * 70)
    print("t-SNE Visualization Generator for ResNet34")
    print("=" * 70)
    
    # Load configuration
    print(f"\n[INFO] Loading configuration from {args.config}...")
    raw_config = load_config(args.config)
    prep_params = raw_config["dataset"]["prep"]["params"].copy()
    
    config = build_config(args.config)
    set_seed(config["seed"])
    
    # Setup device
    device = args.device if args.device else config.get("DEVICE", "cuda:0")
    if not torch.cuda.is_available() and "cuda" in device:
        device = "cpu"
        print(f"[WARNING] CUDA not available, using CPU")
    print(f"[INFO] Using device: {device}")
    
    # Create output directory
    output_dir = args.output_dir
    os.makedirs(output_dir, exist_ok=True)
    print(f"[INFO] Output directory: {output_dir}")
    
    # Load model
    print(f"\n[INFO] Loading model from {args.model_path}...")
    model = TraditionalResNet34(num_classes=len(CLASS_NAMES), pretrained=False)
    
    checkpoint = torch.load(args.model_path, map_location=device)
    model.load_state_dict(checkpoint['model_state_dict'])
    model = model.to(device)
    model.eval()
    
    print(f"[INFO] Model loaded successfully!")
    print(f"  Best accuracy: {checkpoint['target_test_balanced_acc']:.2f}%")
    print(f"  Epoch: {checkpoint['epoch']}")
    
    # Load data
    source_loader, target_loader = load_data(config, prep_params)
    
    # Extract features
    print("\n[INFO] Extracting features...")
    source_features, source_labels = extract_features(model, source_loader, device)
    target_features, target_labels = extract_features(model, target_loader, device)
    
    print(f"  Source features shape: {source_features.shape}")
    print(f"  Target features shape: {target_features.shape}")
    
    # Compute t-SNE
    print("\n[INFO] Computing t-SNE...")
    print("  This may take a few minutes...")
    
    all_features = np.concatenate([source_features, target_features], axis=0)
    all_labels = np.concatenate([source_labels, target_labels], axis=0)
    
    # Create domain labels (0 for source, 1 for target)
    source_domain = np.zeros(len(source_features))
    target_domain = np.ones(len(target_features))
    all_domains = np.concatenate([source_domain, target_domain], axis=0)
    
    # Run t-SNE
    tsne = TSNE(n_components=2, random_state=config["seed"], perplexity=30, n_iter=1000)
    tsne_features = tsne.fit_transform(all_features)
    
    print(f"  t-SNE features shape: {tsne_features.shape}")
    
    # Split back into source and target
    n_source = len(source_features)
    tsne_source = tsne_features[:n_source]
    tsne_target = tsne_features[n_source:]
    
    # Generate plots
    print("\n[INFO] Generating t-SNE plots...")
    
    # Plot 1: Source only
    plot_tsne_source_only(
        tsne_source,
        source_labels,
        CLASS_NAMES,
        os.path.join(output_dir, "tsne_source_only.png")
    )
    
    # Plot 2: Target only
    plot_tsne_target_only(
        tsne_target,
        target_labels,
        CLASS_NAMES,
        os.path.join(output_dir, "tsne_target_only.png")
    )
    
    # Plot 3: Both domains (colored by domain)
    plot_tsne_both_domains(
        tsne_features,
        all_domains,
        os.path.join(output_dir, "tsne_both_domains.png")
    )
    
    print("\n" + "=" * 70)
    print("t-SNE visualization completed successfully!")
    print(f"All plots saved to: {output_dir}")
    print("=" * 70)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Generate t-SNE plots from saved ResNet34 model")
    parser.add_argument(
        "--config",
        type=str,
        default="configs/wafer_resnet_train.yaml",
        help="Path to config file"
    )
    parser.add_argument(
        "--model_path",
        type=str,
        required=True,
        help="Path to saved model checkpoint (best_model.pth)"
    )
    parser.add_argument(
        "--output_dir",
        type=str,
        default="./tsne_output",
        help="Output directory for t-SNE plots"
    )
    parser.add_argument(
        "--device",
        type=str,
        default=None,
        help="Device to use (default: from config)"
    )
    
    args = parser.parse_args()
    main(args)