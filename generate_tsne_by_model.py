"""
Standalone script to generate t-SNE plots from saved models without re-running training.

This script generates three t-SNE plots:
1. Source domain samples (all classes, colored by class)
2. Target domain samples (all classes, colored by class)
3. Both domains (colored by domain: source vs target)

Usage:
    python generate_tsne_plots.py --config configs/wafer_train.yaml --output_dir ./tsne_output
"""

import argparse
import os
import numpy as np
import torch
from torch import nn
from torch.utils.data import DataLoader
from sklearn.manifold import TSNE
import matplotlib.pyplot as plt
from tqdm import tqdm

from model.basenet import build_model, load_pretrain
from utils.dataloader import ImageList
from utils import preprocess
from utils.utils import build_config, set_seed


def get_features(data_loader, G, F, device='cpu', is_target=True):
    """
    Extract features (logits) from the model for t-SNE visualization.

    Args:
        data_loader: DataLoader for the dataset
        G: Encoder model (G1 or G2)
        F: Classifier model (F1 or F2)
        device: Device to run inference on
        is_target: Whether this is target domain (True) or source domain (False)

    Returns:
        logits: Model logits (features before softmax)
        labels_gt: Ground truth labels
        labels_pred: Predicted labels
        labels_domain: Domain labels (0 for source, 1 for target)
    """
    G.eval()
    F.eval()

    all_logits = []
    all_labels_gt = []
    all_labels_pred = []

    with torch.no_grad():
        for batch in tqdm(data_loader, desc=f'Extracting {"target" if is_target else "source"} features'):
            inputs = batch['img_1'].to(device)
            labels = batch['target']

            # Forward pass
            features = G(inputs)
            logits = F(features)

            # Get predictions
            _, predictions = nn.Softmax(dim=1)(logits).max(1)

            # Move to CPU and convert to numpy
            logits = logits.detach().cpu().numpy()
            labels = labels.detach().cpu().numpy()
            predictions = predictions.detach().cpu().numpy()

            all_logits.append(logits)
            all_labels_gt.append(labels)
            all_labels_pred.append(predictions)

    all_logits = np.concatenate(all_logits, axis=0)
    all_labels_gt = np.concatenate(all_labels_gt, axis=0)
    all_labels_pred = np.concatenate(all_labels_pred, axis=0)

    # Create domain labels
    labels_domain = np.ones(len(all_logits)) if is_target else np.zeros(len(all_logits))

    return all_logits, all_labels_gt, all_labels_pred, labels_domain


def scale_to_01_range(x):
    """Scale array to [0, 1] range."""
    value_range = (np.max(x) - np.min(x))
    starts_from_zero = x - np.min(x)
    return starts_from_zero / value_range


def plot_tsne_source_only(tsne_features, labels, class_names, output_path):
    """
    Plot t-SNE for source domain only (colored by class).

    Args:
        tsne_features: 2D t-SNE features (N, 2)
        labels: Class labels (N,)
        class_names: List of class names
        output_path: Path to save the plot
    """
    # Get unique classes present in the data
    unique_classes = np.unique(labels)

    # Define colors for each class
    colors = ['green', 'blue', 'red', 'orange', 'purple', 'yellow', 'cyan', 'pink', 'silver', 'lawngreen']

    plt.figure(figsize=(12, 10))

    # Scale features to [0, 1] range
    x = scale_to_01_range(tsne_features[:, 0])
    y = scale_to_01_range(tsne_features[:, 1])

    # Plot each class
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
    """
    Plot t-SNE for target domain only (colored by class).

    Args:
        tsne_features: 2D t-SNE features (N, 2)
        labels: Class labels (N,)
        class_names: List of class names
        output_path: Path to save the plot
    """
    # Get unique classes present in the data
    unique_classes = np.unique(labels)

    # Define colors for each class
    colors = ['green', 'blue', 'red', 'orange', 'purple', 'yellow', 'cyan', 'pink', 'silver', 'lawngreen']

    plt.figure(figsize=(12, 10))

    # Scale features to [0, 1] range
    x = scale_to_01_range(tsne_features[:, 0])
    y = scale_to_01_range(tsne_features[:, 1])

    # Plot each class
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
            marker='s',  # Square marker for target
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
    """
    Plot t-SNE for both domains (colored by domain only: source vs target).

    Args:
        tsne_features: 2D t-SNE features (N, 2)
        domain_labels: Domain labels (0 for source, 1 for target)
        output_path: Path to save the plot
    """
    plt.figure(figsize=(12, 10))

    # Scale features to [0, 1] range
    x = scale_to_01_range(tsne_features[:, 0])
    y = scale_to_01_range(tsne_features[:, 1])

    # Separate source and target
    source_mask = domain_labels == 0
    target_mask = domain_labels == 1

    # Plot source domain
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

    # Plot target domain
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


def load_models(config, model_dir, device):
    """
    Load the best performing models from saved checkpoints.

    Args:
        config: Configuration dictionary
        model_dir: Directory containing saved model checkpoints
        device: Device to load models on

    Returns:
        G1, G2, F1, F2: Loaded models
    """
    print("[INFO] Building model architecture...")
    config_architecture = config["Architecture"]
    G1, G2, F1, F2 = build_model(config_architecture, DEVICE=device, pretrain=False)

    print("[INFO] Loading model weights...")

    # Load G1 (ViT)
    g1_path = os.path.join(model_dir, "the_best_G1.pth.tar")
    if os.path.exists(g1_path):
        G1 = load_pretrain(G1, pretrain_path=g1_path, device=device, init_weight=False)
        print(f"  ✓ Loaded G1 from {g1_path}")
    else:
        print(f"  ✗ Warning: G1 not found at {g1_path}")

    # Load G2 (ResNet)
    g2_path = os.path.join(model_dir, "the_best_G2.pth.tar")
    if os.path.exists(g2_path):
        G2 = load_pretrain(G2, pretrain_path=g2_path, device=device, init_weight=False)
        print(f"  ✓ Loaded G2 from {g2_path}")
    else:
        print(f"  ✗ Warning: G2 not found at {g2_path}")

    # Load F1 (ViT classifier)
    f1_path = os.path.join(model_dir, "the_best_F1.pth.tar")
    if os.path.exists(f1_path):
        F1 = load_pretrain(F1, pretrain_path=f1_path, device=device, init_weight=False)
        print(f"  ✓ Loaded F1 from {f1_path}")
    else:
        print(f"  ✗ Warning: F1 not found at {f1_path}")

    # Load F2 (ResNet classifier)
    f2_path = os.path.join(model_dir, "the_best_F2.pth.tar")
    if os.path.exists(f2_path):
        F2 = load_pretrain(F2, pretrain_path=f2_path, device=device, init_weight=False)
        print(f"  ✓ Loaded F2 from {f2_path}")
    else:
        print(f"  ✗ Warning: F2 not found at {f2_path}")

    return G1, G2, F1, F2



def main(args):
    print("=" * 70)
    print("t-SNE Visualization Generator")
    print("=" * 70)

    # Load configuration
    print(f"\n[INFO] Loading configuration from {args.config}...")

    # First load raw config to get prep params before they're replaced
    from utils.utils import load_config
    raw_config = load_config(args.config)
    prep_params = raw_config["dataset"]["prep"]["params"].copy()

    # Now build the full config
    config = build_config(args.config)
    set_seed(config["seed"])

    # Setup device
    device = args.device if args.device else config.get("DEVICE", "cuda:0")
    if not torch.cuda.is_available() and "cuda" in device:
        device = "cpu"
        print(f"[WARNING] CUDA not available, using CPU instead")
    print(f"[INFO] Using device: {device}")

    # Create output directory
    output_dir = args.output_dir
    os.makedirs(output_dir, exist_ok=True)
    print(f"[INFO] Output directory: {output_dir}")

    # Determine model directory
    if args.model_dir:
        model_dir = args.model_dir
    else:
        # Use output_path from config
        model_dir = config.get("output_path", "./results")
        # Append output_name if it exists
        if "output_name" in config:
            source_name = config["dataset"]["source"]["name"]
            target_name = config["dataset"]["target"]["name"]
            output_name = config["output_name"] + f"_{source_name}to{target_name}"
            model_dir = os.path.join(model_dir, output_name)

    print(f"[INFO] Model directory: {model_dir}")

    # Load models
    G1, G2, F1, F2 = load_models(config, model_dir, device)

    # Determine which branch to use (default to CNN/G2+F2)
    branch = args.branch.lower()
    if branch == "vit":
        print("[INFO] Using ViT branch (G1 + F1)")
        G, F = G1, F1
        branch_name = "vit"
    elif branch == "cnn":
        print("[INFO] Using CNN branch (G2 + F2)")
        G, F = G2, F2
        branch_name = "cnn"
    else:
        print(f"[ERROR] Invalid branch '{branch}'. Use 'vit' or 'cnn'.")
        return

    # Setup data loaders
    print("\n[INFO] Setting up data loaders...")
    config_data = config["dataset"]
    data_root = config_data["data_root"]
    data_label_dir = config_data["data_label"]

    # Get source and target names
    source_name = config_data["source"]["name"]
    target_name = config_data["target"]["name"]

    # Construct data file paths
    source_data_file = os.path.join(data_label_dir, f"labeled_source_images_{source_name}.txt")

    # For target, try unlabled target file first (SSDA method uses validation_target_images with hardcoded _3)
    # If not found, fall back to unlabeled_target_images
    target_data_file_val = os.path.join(data_label_dir, f"validation_target_images_{target_name}_3.txt")
    target_data_file_unlabeled = os.path.join(data_label_dir, f"unlabeled_target_images_{target_name}_{config_data['target_shot']}.txt")

    if os.path.exists(target_data_file_unlabeled):
        target_data_file = target_data_file_unlabeled
        print(f"  Using unlabeled target data")
    elif os.path.exists(target_data_file_val):
        target_data_file = target_data_file_val
        print(f"  Using validation target data")
    else:
        print(f"[ERROR] Target data file not found. Tried:")
        print(f"  - {target_data_file_val}")
        print(f"  - {target_data_file_unlabeled}")
        return

    print(f"  Source data file: {source_data_file}")
    print(f"  Target data file: {target_data_file}")

    # Check if source file exists
    if not os.path.exists(source_data_file):
        print(f"[ERROR] Source data file not found: {source_data_file}")
        return

    class_names = ['Center', 'Donut', 'Edge-Loc', 'Edge-Ring', 'Loc', 'Scratch', 'Normal']

    # Create transforms using saved prep_params
    transform = preprocess.image_test(
        resize_size=prep_params["resize_size"],
        crop_size=prep_params["crop_size"]
    )

    # Create datasets
    source_dataset = ImageList(
        data_root=data_root,
        data_path=source_data_file,
        transform_w=transform,
        use_cgct_mask=config_data.get("use_cgct_mask", True)
    )

    target_dataset = ImageList(
        data_root=data_root,
        data_path=target_data_file,
        transform_w=transform,
        use_cgct_mask=config_data.get("use_cgct_mask", True)
    )

    # Create data loaders
    batch_size = args.batch_size
    source_loader = DataLoader(
        dataset=source_dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=config_data.get("num_workers", 4),
        pin_memory=True
    )

    target_loader = DataLoader(
        dataset=target_dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=config_data.get("num_workers", 4),
        pin_memory=True
    )

    print(f"  Source dataset: {len(source_dataset)} samples")
    print(f"  Target dataset: {len(target_dataset)} samples")

    # Extract features
    print("\n[INFO] Extracting features...")
    source_logits, source_labels_gt, source_labels_pred, source_domain = get_features(
        source_loader, G, F, device=device, is_target=False
    )
    target_logits, target_labels_gt, target_labels_pred, target_domain = get_features(
        target_loader, G, F, device=device, is_target=True
    )

    print(f"  Source features shape: {source_logits.shape}")
    print(f"  Target features shape: {target_logits.shape}")

    # Calculate accuracies
    source_acc = (source_labels_pred == source_labels_gt).mean() * 100
    target_acc = (target_labels_pred == target_labels_gt).mean() * 100
    print(f"  Source accuracy: {source_acc:.2f}%")
    print(f"  Target accuracy: {target_acc:.2f}%")

    # Save extracted features as .npz
    # npz_path = os.path.join(output_dir, f"features_{branch_name}.npz")
    # np.savez(
    #     npz_path,
    #     source_logits=source_logits,
    #     source_labels_gt=source_labels_gt,
    #     source_labels_pred=source_labels_pred,
    #     target_logits=target_logits,
    #     target_labels_gt=target_labels_gt,
    #     target_labels_pred=target_labels_pred,
    #     class_names=class_names
    # )
    # print(f"[INFO] Saved features to {npz_path}")

    # Compute t-SNE
    print("\n[INFO] Computing t-SNE...")
    print("  This may take a few minutes...")

    # Combine source and target features for joint t-SNE
    all_logits = np.concatenate([source_logits, target_logits], axis=0)
    all_labels = np.concatenate([source_labels_gt, target_labels_gt], axis=0)
    all_domains = np.concatenate([source_domain, target_domain], axis=0)

    # Run t-SNE
    tsne = TSNE(n_components=2, random_state=config["seed"], perplexity=30, n_iter=1000)
    tsne_features = tsne.fit_transform(all_logits)

    print(f"  t-SNE features shape: {tsne_features.shape}")

    # Split back into source and target
    n_source = len(source_logits)
    tsne_source = tsne_features[:n_source]
    tsne_target = tsne_features[n_source:]

    # Generate plots
    print("\n[INFO] Generating t-SNE plots...")

    # Plot 1: Source only
    plot_tsne_source_only(
        tsne_source,
        source_labels_gt,
        class_names,
        os.path.join(output_dir, f"tsne_source_{branch_name}.png")
    )

    # Plot 2: Target only
    plot_tsne_target_only(
        tsne_target,
        target_labels_gt,
        class_names,
        os.path.join(output_dir, f"tsne_target_{branch_name}.png")
    )

    # Plot 3: Both domains (colored by domain)
    plot_tsne_both_domains(
        tsne_features,
        all_domains,
        os.path.join(output_dir, f"tsne_both_domains_{branch_name}.png")
    )

    print("\n" + "=" * 70)
    print("t-SNE visualization completed successfully!")
    print(f"All plots saved to: {output_dir}")
    print("=" * 70)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Generate t-SNE plots from saved models")
    parser.add_argument(
        "--config",
        type=str,
        default="configs/wafer_train.yaml",
        help="Path to config file (default: configs/wafer_train.yaml)"
    )
    parser.add_argument(
        "--model_dir",
        type=str,
        default=None,
        help="Directory containing saved models (default: auto-detect from config)"
    )
    parser.add_argument(
        "--output_dir",
        type=str,
        default="./tsne_output",
        help="Output directory for t-SNE plots (default: ./tsne_output)"
    )
    parser.add_argument(
        "--branch",
        type=str,
        choices=["vit", "cnn"],
        default="cnn",
        help="Which branch to use for feature extraction (default: cnn)"
    )
    parser.add_argument(
        "--batch_size",
        type=int,
        default=64,
        help="Batch size for data loading (default: 64)"
    )
    parser.add_argument(
        "--device",
        type=str,
        default=None,
        help="Device to use (default: auto-detect from config)"
    )

    args = parser.parse_args()
    main(args)