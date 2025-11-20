import argparse
import os
import shutil
from sklearn.metrics import balanced_accuracy_score
import trainer
import trainer_warmup as trainer_warmup 
from log_utils.utils import ReDirectSTD
from model.basenet import build_model
from utils.dataloader import build_data
from utils.utils import build_config, set_seed, write_logs
from utils.generate_plots import plot_confusion_matrix, plot_branch_training_curves
from sklearn.metrics import confusion_matrix, balanced_accuracy_score
import numpy as np
import torch
import logging
from datetime import datetime


def parse_opt(known=False):
    parser = argparse.ArgumentParser(description="The proposed method")
    parser.add_argument(
        "--cfg",
        type=str,
        default="configs/train.yaml",
        help="config.yaml path",
    )

    return parser.parse_known_args()[0] if known else parser.parse_args()


def setup_plotting_logger(output_dir):
    """Setup a logger for plotting"""
    log_file = os.path.join(output_dir, f"plots_{datetime.now().strftime('%Y%m%d_%H%M%S')}.log")
    logger = logging.getLogger('PlottingLogger')
    logger.setLevel(logging.INFO)
    
    # Clear any existing handlers
    logger.handlers = []
    
    file_handler = logging.FileHandler(log_file)
    file_handler.setLevel(logging.INFO)
    
    console_handler = logging.StreamHandler()
    console_handler.setLevel(logging.INFO)
    
    formatter = logging.Formatter('%(asctime)s - %(name)s - %(levelname)s - %(message)s')
    file_handler.setFormatter(formatter)
    console_handler.setFormatter(formatter)
    
    logger.addHandler(file_handler)
    logger.addHandler(console_handler)
    
    return logger


def generate_final_plots(config, G1, G2, F1, F2, dset_loaders, results_log):
    """Generate enhanced plots for both CNN and ViT branches"""
    
    # Get class names
    CLASS_NAMES = ['Center', 'Donut', 'Edge-Loc', 'Edge-Ring', 'Loc', 'Scratch', 'Normal']
    
    source_name = config["dataset"]["source"]["name"]
    target_name = config["dataset"]["target"]["name"]
    output_log_name = config["output_name"] + f"_{source_name}to{target_name}"
    
    plot_output_dir = os.path.join("logs", output_log_name)
    os.makedirs(plot_output_dir, exist_ok=True)
    
    # Setup logger for plotting
    logger = setup_plotting_logger(plot_output_dir)
    
    logger.info("=" * 70)
    logger.info("Generating Enhanced Plots for ECB Training")
    logger.info("=" * 70)
    
    DEVICE = config["DEVICE"]
    
    # Set models to eval mode
    G1.eval()
    G2.eval()
    F1.eval()
    F2.eval()
    
    # ========== 1. Training Curves (Overall) ==========
    logger.info("\n" + "=" * 70)
    logger.info("7. Generating Branch-Specific Training Curves")
    logger.info("=" * 70)
    
    if results_log and 'cnn_loss' in results_log[0]:
        plot_branch_training_curves(results_log, plot_output_dir, logger)
    else:
        logger.warning("Branch-specific metrics not available in results_log")

    # ========== 2. Evaluate and get predictions for both branches ==========
    logger.info("\n" + "=" * 70)
    logger.info("2. Evaluating Both Branches on Target Test Set")
    logger.info("=" * 70)
    
    all_preds_cnn = []
    all_preds_vit = []
    all_labels = []
    
    with torch.no_grad():
        for data in dset_loaders["target_test"]:
            inputs = data["img_1"].to(DEVICE)
            labels = data["target"]
            
            # CNN predictions
            cnn_features = G2(inputs)
            cnn_logits = F2(cnn_features)
            cnn_preds = torch.argmax(cnn_logits, dim=1)
            
            # ViT predictions
            vit_features = G1(inputs)
            vit_logits = F1(vit_features)
            vit_preds = torch.argmax(vit_logits, dim=1)
            
            all_preds_cnn.extend(cnn_preds.cpu().numpy())
            all_preds_vit.extend(vit_preds.cpu().numpy())
            all_labels.extend(labels.numpy())
    
    all_preds_cnn = np.array(all_preds_cnn)
    all_preds_vit = np.array(all_preds_vit)
    all_labels = np.array(all_labels)
    
    # Calculate balanced accuracy for both branches
    cnn_bal_acc = balanced_accuracy_score(all_labels, all_preds_cnn) * 100
    vit_bal_acc = balanced_accuracy_score(all_labels, all_preds_vit) * 100
    
    logger.info(f"CNN Balanced Accuracy: {cnn_bal_acc:.2f}%")
    logger.info(f"ViT Balanced Accuracy: {vit_bal_acc:.2f}%")
    
    # Determine which branch has higher balanced accuracy
    better_branch = "CNN" if cnn_bal_acc >= vit_bal_acc else "ViT"
    logger.info(f"\nBetter Branch for t-SNE: {better_branch} (Balanced Acc: {max(cnn_bal_acc, vit_bal_acc):.2f}%)")
    
    # ========== 3. Confusion Matrix for CNN Branch ==========
    logger.info("\n" + "=" * 70)
    logger.info("3. Generating Confusion Matrix for CNN Branch")
    logger.info("=" * 70)
    
    conf_matrix_cnn = confusion_matrix(all_labels, all_preds_cnn)
    plot_confusion_matrix(
        conf_matrix_cnn,
        CLASS_NAMES,
        plot_output_dir,
        logger,
        title=f"CNN Confusion Matrix - {source_name} to {target_name}"
    )
    
    # ========== 4. Confusion Matrix for ViT Branch ==========
    logger.info("\n" + "=" * 70)
    logger.info("4. Generating Confusion Matrix for ViT Branch")
    logger.info("=" * 70)
    
    conf_matrix_vit = confusion_matrix(all_labels, all_preds_vit)
    
    # Save ViT confusion matrix with different name
    vit_cm_dir = plot_output_dir
    os.makedirs(vit_cm_dir, exist_ok=True)
    
    import matplotlib.pyplot as plt
    import seaborn as sns
    
    plt.figure(figsize=(10, 8))
    conf_matrix_norm = conf_matrix_vit.astype('float') / conf_matrix_vit.sum(axis=1)[:, np.newaxis]
    sns.heatmap(conf_matrix_norm, annot=True, fmt='.2f', cmap='Blues',
                xticklabels=CLASS_NAMES, yticklabels=CLASS_NAMES,
                cbar_kws={'label': 'Normalized Count'})
    
    plt.title(f"ViT Confusion Matrix - {source_name} to {target_name}", fontsize=14, pad=20)
    plt.ylabel('True Label', fontsize=12)
    plt.xlabel('Predicted Label', fontsize=12)
    plt.xticks(rotation=45, ha='right')
    plt.yticks(rotation=0)
    
    plt.tight_layout()
    save_path = os.path.join(vit_cm_dir, 'confusion_matrix_vit.png')
    plt.savefig(save_path, dpi=300, bbox_inches='tight')
    plt.close()
    
    logger.info(f"ViT confusion matrix saved to {save_path}")
    
   
    logger.info("\n" + "=" * 70)
    logger.info("PLOTTING SUMMARY")
    logger.info("=" * 70)
    logger.info(f"All plots saved to: {plot_output_dir}")
    logger.info("\nGenerated Plots:")
    logger.info("  1. Training curves (overall)")
    logger.info("  2. CNN confusion matrix")
    logger.info("  3. ViT confusion matrix")
    logger.info(f"  CNN: {cnn_bal_acc:.2f}% balanced accuracy")
    logger.info(f"  ViT: {vit_bal_acc:.2f}% balanced accuracy")
    logger.info(f"  Better: {better_branch}")
    logger.info("=" * 70)


def main(args):
    config = build_config(args.cfg)
    set_seed(config["seed"])

    ### write trainer.py ###
    shutil.copy("trainer.py", os.path.join(config["output_path"]))
    ########################

    ### prepare data ###
    config_data = config["dataset"]
    dsets, dset_loaders = build_data(config_data)
    ####################

    ### get model ###    
    config_architecture = config["Architecture"]
    G1, G2, F1, F2 = build_model(config_architecture, DEVICE=config["DEVICE"])
    #################

    ### Warmup Stage ####
    if config["warmup"]:
        
        # Print the config info to the log file
        out_file_warmup = config["out_file_warmup"]
        write_logs(out_file_warmup, str(config))
        
        # Create a new log file for warmup (logs/..._preatrained_warmup.txt)
        log_file_name_warmup = os.path.join("./logs", config_data["name"], config["output_path_warmup"].split("/")[-1] + ".txt")
        re = ReDirectSTD(log_file_name_warmup, "stdout", True)
        
        # Save the trainer_warmup.py file to the output path
        shutil.copy("trainer_warmup.py", os.path.join(config["output_path_warmup"]))
        
        # Begin the warmup stage
        log_str = "==> Step 1: Pre-training on the labeled dataset ..."
        write_logs(out_file_warmup, log_str, colors=True)
        
        # Train on labeled data
        G1, G2, F1, F2 = trainer_warmup.train_labeled_data(
            config, G1, G2, F1, F2, dset_loaders
        )

        log_str = "==> Finished pre-training on source!\n"
        write_logs(out_file_warmup, log_str, colors=True)

        # Save the best model paths when finished
        config_backbone = config["Architecture"]["Backbone"]
        config_backbone["pretrained_1"] = (
            config["output_path_warmup"] + "/the_best_G1_pretrained.pth.tar"
        )
        config_backbone["pretrained_2"] = (
            config["output_path_warmup"] + "/the_best_G2_pretrained.pth.tar"
        )

        config_classifier = config["Architecture"]["Classifier"]
        config_classifier["pretrained_F1"] = (
            config["output_path_warmup"] + "/the_best_F1_pretrained.pth.tar"
        )
        config_classifier["pretrained_F2"] = (
            config["output_path_warmup"] + "/the_best_F2_pretrained.pth.tar"
        )
        
        # Turn off save the content in terminal when finished warmup
        re.set_continue_write(False)
        
        # Load again the model for the next stage
        G1, G2, F1, F2 = build_model(config_architecture, DEVICE=config["DEVICE"])
    ###########################################
    
    ### Adaptation Stage ###    
    # Print the config info to the log file
    out_file = config["out_file"]
    write_logs(out_file, str(config))
    
    # Create a new log file for warmup (logs/..._baseline.txt)
    log_file_name = os.path.join("./logs", config_data["name"], config["output_path"].split("/")[-1] + ".txt")
    ReDirectSTD(log_file_name, "stdout", True, True)
    
    # Begin the adaptation stage
    log_str = "==> Starting the adaptation"
    write_logs(out_file, log_str, colors=True)

    # Train on all data
    G1, G2, F1, F2,results_log = trainer.train(config, G1, G2, F1, F2, dset_loaders)

    log_str = "Finished training and evaluation!"
    write_logs(out_file, log_str, colors=True)
    ##########################
    
    ### Generate Final Plots ###
    log_str = "\n==> Generating final plots..."
    write_logs(out_file, log_str, colors=True)
    
    try:
        G1.load_state_dict(torch.load(os.path.join(config["output_path"], "the_best_G1.pth.tar")))
        G2.load_state_dict(torch.load(os.path.join(config["output_path"], "the_best_G2.pth.tar")))
        F1.load_state_dict(torch.load(os.path.join(config["output_path"], "the_best_F1.pth.tar")))
        F2.load_state_dict(torch.load(os.path.join(config["output_path"], "the_best_F2.pth.tar")))

        generate_final_plots(config, G1, G2, F1, F2, dset_loaders, results_log)
        log_str = "==> Plot generation completed successfully!"
        write_logs(out_file, log_str, colors=True)
    except Exception as e:
        log_str = f"==> Error generating plots: {str(e)}"
        write_logs(out_file, log_str, colors=True)
        print(f"Error generating plots: {str(e)}")


if __name__ == "__main__":
    args = parse_opt()
    main(args)