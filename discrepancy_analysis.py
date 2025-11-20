
import argparse
import os
import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader
import matplotlib.pyplot as plt
from tqdm import tqdm

from model.basenet import build_model, load_pretrain
from utils.dataloader import ImageList
from utils import preprocess
from utils.utils import build_config, set_seed


def load_checkpoint_models(checkpoint_path, config, device):
    """Load models from checkpoint file."""
    # Build model architecture
    config_architecture = config["Architecture"]
    G1, G2, F1, F2 = build_model(config_architecture, DEVICE=device, pretrain=False)
    
    # Load checkpoint
    checkpoint = torch.load(checkpoint_path, map_location=device)
    
    G1.load_state_dict(checkpoint['G1'])
    G2.load_state_dict(checkpoint['G2'])
    F1.load_state_dict(checkpoint['F1'])
    F2.load_state_dict(checkpoint['F2'])
    
    G1.to(device)
    G2.to(device)
    F1.to(device)
    F2.to(device)
    
    return G1, G2, F1, F2, checkpoint.get('step', 0)


def analyze_discrepancy(G1, F1, F2, data_loader, device, num_classes=7):
    """Calculate per-class discrepancy."""
    G1.eval()
    F1.eval()
    F2.eval()
    
    class_discrepancy = {i: [] for i in range(num_classes)}
    
    with torch.no_grad():
        for batch in tqdm(data_loader, desc='Analyzing discrepancy'):
            images = batch['img_1'].to(device)
            labels = batch['target']
            
            # Get features from ViT encoder
            vit_features = G1(images)
            output_t1 = F1(vit_features)
            output_t2 = F2(vit_features)
            
            # Calculate per-sample discrepancy
            per_sample_dis = torch.mean(
                torch.abs(F.softmax(output_t1, dim=1) - F.softmax(output_t2, dim=1)), 
                dim=1
            )
            
            # Group by class
            for dis, label in zip(per_sample_dis.cpu(), labels):
                class_discrepancy[label.item()].append(dis.item())
    
    # Calculate average per class
    avg_discrepancy = {}
    for cls in range(num_classes):
        if len(class_discrepancy[cls]) > 0:
            avg_discrepancy[cls] = np.mean(class_discrepancy[cls])
        else:
            avg_discrepancy[cls] = 0.0
    
    return avg_discrepancy


def plot_discrepancy_evolution(results, class_names, output_path):
    """Plot discrepancy evolution across steps for each class."""
    steps = sorted(results.keys())
    num_classes = len(class_names)
    
    plt.figure(figsize=(14, 8))
    
    colors = ['green', 'blue', 'red', 'orange', 'purple', 'brown', 'pink']
    markers = ['o', 's', '^', 'v', 'D', 'p', '*']
    
    for cls in range(num_classes):
        discrepancies = [results[step][cls] for step in steps]
        plt.plot(steps, discrepancies, 
                marker=markers[cls % len(markers)], 
                color=colors[cls % len(colors)],
                label=class_names[cls],
                linewidth=2,
                markersize=8)
    
    plt.xlabel('Training Step', fontsize=12, fontweight='bold')
    plt.ylabel('Average Discrepancy', fontsize=12, fontweight='bold')
    plt.title('Classifier Discrepancy Evolution During Finding Stage', fontsize=14, fontweight='bold')
    plt.legend(loc='best', fontsize=10)
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig(output_path, dpi=300, bbox_inches='tight')
    plt.close()
    print(f"[INFO] Saved plot: {output_path}")


def main(args):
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
    
    # Determine checkpoint directory
    if args.checkpoint_dir:
        checkpoint_dir = args.checkpoint_dir
    else:
        # Auto-detect from config output path
        model_dir = config.get("output_path", "./results")
        if "output_name" in config:
            source_name = config["dataset"]["source"]["name"]
            target_name = config["dataset"]["target"]["name"]
            output_name = config["output_name"] + f"_{source_name}to{target_name}"
            model_dir = os.path.join(model_dir, output_name)
        checkpoint_dir = os.path.join(model_dir, 'checkpoints')
    
    print(f"[INFO] Checkpoint directory: {checkpoint_dir}")
    
    # Create output directory
    os.makedirs(args.output_dir, exist_ok=True)
    
    # Find all checkpoint files
    checkpoint_files = sorted([f for f in os.listdir(checkpoint_dir) if f.startswith('checkpoint_step_')])
    
    if not checkpoint_files:
        print(f"[ERROR] No checkpoint files found in {checkpoint_dir}")
        return
    
    print(f"[INFO] Found {len(checkpoint_files)} checkpoints")
    
    # Setup data loader
    print("\n[INFO] Setting up data loader...")
    config_data = config["dataset"]
    data_root = config_data["data_root"]
    data_label_dir = config_data["data_label"]
    target_name = config_data["target"]["name"]
    
    # Use target test data
    target_data_file = os.path.join(data_label_dir, f"unlabeled_target_images_{target_name}_{config_data['target_shot']}.txt")
    
    if not os.path.exists(target_data_file):
        print(f"[ERROR] Target data file not found: {target_data_file}")
        return
    
    print(f"  Target data file: {target_data_file}")
    
    class_names = ['Center', 'Donut', 'Edge-Loc', 'Edge-Ring', 'Loc', 'Scratch', 'Normal']
    
    # Load prep_params
    prep_dict_path = os.path.join(checkpoint_dir, "../prep_params.pt")
    if os.path.exists(prep_dict_path):
        prep_params = torch.load(prep_dict_path, map_location='cpu')
    else:
        prep_params = {"resize_size": 256, "crop_size": 224}
        print(f"[WARNING] prep_params.pt not found, using defaults")
    
    transform = preprocess.image_test(
        resize_size=prep_params["resize_size"],
        crop_size=prep_params["crop_size"]
    )
    
    target_dataset = ImageList(
        data_root=data_root,
        data_path=target_data_file,
        transform_w=transform,
        use_cgct_mask=config_data.get("use_cgct_mask", True)
    )
    
    target_loader = DataLoader(
        dataset=target_dataset,
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=config_data.get("num_workers", 4),
        pin_memory=True
    )
    
    print(f"  Target dataset: {len(target_dataset)} samples")
    
    # Analyze each checkpoint
    results = {}
    
    for checkpoint_file in checkpoint_files:
        checkpoint_path = os.path.join(checkpoint_dir, checkpoint_file)
        print(f"\n[INFO] Loading {checkpoint_file}...")
        
        G1, G2, F1, F2, step = load_checkpoint_models(checkpoint_path, config, device)
        
        print(f"  Analyzing step {step}...")
        avg_discrepancy = analyze_discrepancy(G1, F1, F2, target_loader, device)
        
        results[step] = avg_discrepancy
        
        # Print results for this step
        print(f"\n{'='*50}")
        print(f"Step {step}")
        print(f"{'='*50}")
        for cls in range(len(class_names)):
            print(f"{class_names[cls]:12s}: {avg_discrepancy[cls]:.4f}")
    
    # Print summary table
    print(f"\n{'='*70}")
    print("Summary: Discrepancy Evolution")
    print(f"{'='*70}")
    print(f"{'Class':12s}", end='')
    for step in sorted(results.keys()):
        print(f"  Step{step:3d}", end='')
    print()
    print('-' * 70)
    
    for cls in range(len(class_names)):
        print(f"{class_names[cls]:12s}", end='')
        for step in sorted(results.keys()):
            print(f"  {results[step][cls]:.4f}", end='')
        print()
    
    # Generate plot
    print(f"\n[INFO] Generating plot...")
    plot_path = os.path.join(args.output_dir, 'discrepancy_evolution.png')
    plot_discrepancy_evolution(results, class_names, plot_path)
    
    # Save results as numpy file
    # npz_path = os.path.join(args.output_dir, 'discrepancy_results.npz')
    # np.savez(npz_path, results=results, class_names=class_names)
    # print(f"[INFO] Saved results to {npz_path}")
    
    print("\n" + "=" * 70)
    print("Analysis completed successfully!")
    print(f"Results saved to: {args.output_dir}")
    print("=" * 70)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Analyze classifier discrepancy from Finding stage checkpoints")
    parser.add_argument(
        "--config",
        type=str,
        default="configs/wafer_train.yaml",
        help="Path to config file (default: configs/wafer_train.yaml)"
    )
    parser.add_argument(
        "--checkpoint_dir",
        type=str,
        default=None,
        help="Directory containing Finding stage checkpoints (default: auto-detect from config)"
    )
    parser.add_argument(
        "--output_dir",
        type=str,
        default="./discrepancy_analysis",
        help="Output directory for analysis results (default: ./discrepancy_analysis)"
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