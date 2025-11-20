# Domain Adaptation for Semiconductor Wafer Defect Classification Using Explicitly Class-specific Boundaries
This repository contains the implementation of ECB (Explicit Class-specific Boundary) for wafer map defect classification using domain adaptation techniques on WM811K and MixedWM38 datasets. The Original paper of ECB is linked as below.

> Ba-Hung Ngo*, Nhat-Tuong Do-Tran*, Tuan-Ngoc Nguyen, Hae-Gon Jeon and Tae Jong Choi† 
<br>Accepted In IEEE/CVF Conference on Computer Vision and Pattern Recognition (<a href="https://cvpr.thecvf.com/Conferences/2024/">CVPR 2024</a>).

<div align="center">

[![PWC](https://img.shields.io/badge/PDF-blue)](https://openaccess.thecvf.com/content/CVPR2024/papers/Ngo_Learning_CNN_on_ViT_A_Hybrid_Model_to_Explicitly_Class-specific_CVPR_2024_paper.pdf)
[![PWC](https://img.shields.io/badge/Supp-7DCBFF)](https://openaccess.thecvf.com/content/CVPR2024/supplemental/Ngo_Learning_CNN_on_CVPR_2024_supplemental.pdf)
[![PWC](https://img.shields.io/badge/ArXiv-b31b1b)](https://arxiv.org/abs/2403.18360)
[![PWC](https://img.shields.io/badge/Project%20Page-0047ab)](https://dotrannhattuong.github.io/ECB/website/)
[![PWC](https://img.shields.io/badge/Presentation-ff0000)](https://www.youtube.com/watch?v=ZYAhJLIkR_4)
[![PWC](https://img.shields.io/badge/Bibtex-CB8CEA)](#citation)

</div>

## 1. Prepare
### Environment
```bash
conda env create -f environment.yml
```

## 2. Dataset
### Dataset Sources
**WM811K:** [Download Link](http://mirlab.org/dataSet/public/)
- Reference: Wu, M. J., Jang, J. S. R., & Chen, J. L. (2015). "Wafer Map Failure Pattern Recognition and Similarity Ranking for Large-Scale Data Sets." *IEEE Transactions on Semiconductor Manufacturing*, 28(1), 1-12.

**MixedWM38:** [Download Link](https://github.com/Junliangwangdhu/WaferMap)
- Reference: Wei, Y., & Wang, H. (2020). "Deformable Convolutional Networks for Efficient Mixed-Type Wafer Defect Pattern Recognition." *IEEE Transactions on Semiconductor Manufacturing*, 33(4), 587-596.

### Setup
Setup the files and folders as below
```
ECB/
        ├── wafer_raw_data/
        │   ├── WM811K.pkl
        │   └── MixedWM38.npz
        ├── dataset/
        │   ├── wafer_images/
        │   │   ├── wm811k/
        │   │   └── mixedwm38/
        │   └── wafer_ssda/ # .txt for SSDA splits

```

### Run
```bash
python utils/preprocess_wafer_maps.py
```

### Preprocessing Results
After preprocessing with Random and Near-full classes excluded:

**WM811K:**
- Center: 4,294 wafers
- Donut: 555 wafers
- Edge-Loc: 5,189 wafers
- Edge-Ring: 9,680 wafers
- Loc: 3,593 wafers
- Scratch: 1,193 wafers
- Normal: 4,084 wafers

**MixedWM38:**
- Center: 1,000 wafers
- Donut: 1,000 wafers
- Edge-Loc: 1,000 wafers
- Edge-Ring: 1,000 wafers
- Loc: 1,000 wafers
- Scratch: 1,000 wafers
- Normal: 1,000 wafers

The `.txt` files for the ECB training and testing will be saved under ECB/dataset/wafer_ssda.

## 3. ResNet34 Baseline Experiment

### Command
```bash
python train_resnet34.py --cfg configs/wafer_resnet_train.yaml
```

### Configuration File
Edit `configs/wafer_resnet_train.yaml` to set:
- Dataset paths
- Source and target domains (e.g., WM811K → MixedWM38)
- Batch size, learning rate, epochs
- Number of labeled samples per class in target domain

### Output Files
- **log.txt**: Training progress, accuracy, F1-score, precision, recall per epoch
- **the_best_model.pth.tar**: Best performing model weights on target validation set
- **confusion_matrix.png**: Confusion matrix showing classification performance per class

## 4. ECB Experiment

### Command
```bash
python train.py --cfg configs/wafer_train.yaml
```

### Configuration File
Edit `configs/wafer_train.yaml` to configure the parameters. Details are described in [CONFIG.md](./configs/CONFIG.md)

### Output Files

**Warmup Stage:**
- **the_best_G1_pretrained.pth.tar**: Pre-trained CNN encoder on source labeled data
- **the_best_G2_pretrained.pth.tar**: Pre-trained ViT encoder on source labeled data

**Adaptation Stage:**
- **the_best_G1.pth.tar**: Final CNN encoder after domain adaptation
- **the_best_G2.pth.tar**: Final ViT encoder after domain adaptation
- **the_best_F1.pth.tar**: CNN classifier (source + target)
- **the_best_F2.pth.tar**: ViT classifier (pseudo classifier)
- **confusion_matrix.png**: Confusion matrix showing classification performance per class

#### Log Files
- Training progress for both warmup and adaptation stages
- Per-epoch metrics: CNN accuracy, ViT accuracy
- Source test, target validation, and target test results
- Best model checkpoints saved based on target validation performance

## 5. t-SNE Visualization (ECB Models)

### Command Example
```bash
python generate_tsne_by_model.py --config configs/wafer_train.yaml --model_dir ecb_result/results/wafer_ssda/wm811k_to_mixedwm38_SSDA_3_wafer_ecb --output_dir ./tsne_output/ecb/wm811ktomizedwm38 --branch cnn
```

### Output Files
- **tsne_source_[domain]_[branch].png**: Source domain feature space
- **tsne_target_[domain]_[branch].png**: Target domain feature space

## 6. t-SNE Visualization (ResNet34 Baseline)

### Command Example
```bash
python generate_tsne_resnet.py --model_path results/wafer_ssda/wm811k_to_mixedwm38_SSDA_3_resnet34_baseline/resnet34_baseline_wm811ktomixedwm38/best_model.pth --output_dir ./tsne_output/resnet/wm811ktomizedwm38
```


### Output Files
- **tsne_source_resnet34_[domain].png**: Source domain features
- **tsne_target_resnet34_[domain].png**: Target domain features

## 7. Discrepancy Analysis

### Command Example
```bash
python discrepancy_analysis.py  --checkpoint_dir results\wafer_ssda\wm811k_to_mixedwm38_SSDA_3_wafer_ecb --output_dir ./discrepancy_analysis_wm811ktomixedwm38
```

### Generated Files
- **discrepancy_evolution.png**: Distribution of discrepancy values


## License
This project is licensed under the MIT License - see the [LICENSE](LICENSE) file for details.
