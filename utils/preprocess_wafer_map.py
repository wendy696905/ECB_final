
import os
import numpy as np
import pandas as pd
import cv2
from collections import defaultdict
import logging
from datetime import datetime

RAW_DATA_DIR = "wafer_raw_data"
SSDA_DATASETS_DIR = "dataset"
WAFER_SSDA_DIR = "wafer_ssda"
WAFER_IMAGES_DIR = "wafer_images"
SEED = 42
CLASS_INDEX = {
    'Center': 0,
    'Donut': 1,
    'Edge-Loc': 2,
    'Edge-Ring': 3,
    'Loc': 4,
    'Near-full': 7,
    'Scratch': 5,
    'Random': 8,
    "Normal": 6
}
VALIDATION_SAMPLES_PER_CLASS = 3

class WaferDataProcessor:
    def __init__(self):
        """
        ECB/
        ├── wafer_raw_data/
        │   ├── WM811K.pkl
        │   └── Wafer_Map_Datasets.npz (MixedWM38)
        ├── dataset/
        │   ├── wafer_images/
        │   │   ├── wm811k/
        │   │   └── mixedwm38/
        │   └── wafer_ssda/ # .txt for SSDA splits
        """
        # CUDA setup
        # self.device = device
        # if device.startswith('cuda'):
        #     if not torch.cuda.is_available():
        #         self.logger.warning("Warning: CUDA not available, falling back to CPU")
        #         self.device = 'cpu'
        #     else:
        #         gpu_id = int(device.split(':')[1]) if ':' in device else 0
        #         if gpu_id >= torch.cuda.device_count():
        #             self.logger.warning(f"Warning: GPU {gpu_id} not available, using GPU 0")
        #             self.device = 'cuda:0'
        #         torch.cuda.set_device(self.device)
        #         self.logger.info(f"Using device: {self.device}")
        #         self.logger.info(f"GPU: {torch.cuda.get_device_name(self.device)}")
        #         self.logger.info(f"Memory: {torch.cuda.get_device_properties(self.device).total_memory / 1e9:.1f} GB")

        self.raw_data_dir = RAW_DATA_DIR
        self.dataset_dir = SSDA_DATASETS_DIR
        self.wafer_ssda_dir = os.path.join(self.dataset_dir, WAFER_SSDA_DIR)
        self.wafer_images_dir = os.path.join(self.dataset_dir, WAFER_IMAGES_DIR)
        self.logs_dir = "logs"

        os.makedirs(self.wafer_ssda_dir, exist_ok=True)
        os.makedirs(self.wafer_images_dir, exist_ok=True)
        os.makedirs(os.path.join(self.wafer_images_dir, "wm811k"), exist_ok=True)
        os.makedirs(os.path.join(self.wafer_images_dir, "mixedwm38"), exist_ok=True)
        os.makedirs(self.logs_dir, exist_ok=True)

        self._setup_logging()

        # Class mapping for MixedWM38
        # TODO: check the order if it matches the dataset
        self.mixedwm38_class_mapping = {
            0: 'Center',
            1: 'Donut',
            2: 'Edge-Loc',
            3: 'Edge-Ring',
            4: 'Loc',
            5: 'Near-full',
            6: 'Scratch',
            7: 'Random',
            8: 'Normal'
        }
    
    def _setup_logging(self):
        """
        Set up logging configuration.
        """
        log_file = os.path.join(self.logs_dir, f"preprocess_wafer_{datetime.now().strftime('%Y%m%d_%H%M%S')}.log")
        # Create logger
        self.logger = logging.getLogger('WaferPreprocessor')
        self.logger.setLevel(logging.INFO)
        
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
        self.logger.addHandler(file_handler)
        self.logger.addHandler(console_handler)
        
        self.logger.info(f"Logging initialized. Log file: {log_file}")
    
    def _save_wafer_map_image(self, wafer_map, file_path, target_size=(224, 224)):
        """
        Save the wafer map as a target size image file using CUDA acceleration when available..
        """
        try:
            # Convert to numpy array if not already
            wafer_map = np.array(wafer_map, dtype=np.uint8)
            
            # 0: background, 1: normal, 2: defect
            wafer_map_scaled = (wafer_map * 127).astype(np.uint8)  # 0->0, 1->127, 2->254
            
            # Resize the image
            resized = cv2.resize(wafer_map_scaled, target_size, interpolation=cv2.INTER_CUBIC)
            
            # Save as PNG
            success = cv2.imwrite(file_path, resized)
            if not success:
                self.logger.error(f"Failed to save image: {file_path}")
                return False
                
            return True
        except Exception as e:
            self.logger.error(f"Error saving wafer map image: {e}")
            return False

    def process_wm811k_data(self):
        """
        Process the WM-811K dataset.
        """
        self.logger.info("Processing WM-811K dataset...")

        pkl_file = os.path.join(self.raw_data_dir, "WM811K.pkl")
        if not os.path.exists(pkl_file):
            raise FileNotFoundError(f"WM811K.pkl is not found in {self.raw_data_dir}.")
        
        df = pd.read_pickle(pkl_file)
        # Filter out samples without failureType labeling
        df = df.dropna(subset=['failureType'])
        self.logger.info(f"Total labeled samples in WM-811K: {len(df)}")
        # Filter the numpy array type failureType entries
        df = df[df['failureType'].apply(lambda x: isinstance(x, str))]
        # Filter the Near-full and Random classes
        other_data = df[(df['failureType'] != 'none') & (df['failureType'] != 'Near-full') & (df['failureType'] != 'Random')]
        self.logger.info(f"Samples excluding 'none' in WM-811K: {len(other_data)}")
        class_counts = other_data['failureType'].value_counts()
        
        self.logger.info("Class distribution in WM-811K:")
        for class_name, count in class_counts.items():
            self.logger.info(f"{class_name}: {count}")

        none_data = df[df['failureType'] == 'none']

        avg_count = int(class_counts.mean())
        np.random.seed(SEED)
        none_data_sampled = none_data.sample(n=avg_count, random_state=SEED)
        self.logger.info(f"Sampled 'none' class from {len(none_data)} to {avg_count} samples")

        valid_data = pd.concat([other_data, none_data_sampled], ignore_index=True)
        self.logger.info(f"Total valid samples in WM-811K (including balanced 'none'): {len(valid_data)}")

        image_info = []
        wm811k_image_dir = os.path.join(self.wafer_images_dir, "wm811k")
        for idx, row in valid_data.iterrows():
            wafer_map = row['waferMap']
            failure_type = row['failureType']
            lot_id = row['lotName']
            wafer_id = row['waferIndex']
            if failure_type == 'none':
                failure_type = 'Normal'
            file_name = f"{failure_type}_{lot_id}_{wafer_id}.png"
            file_path = os.path.join(wm811k_image_dir, file_name)

            if self._save_wafer_map_image(wafer_map, file_path):
                image_info.append({
                    "file_name": file_name,
                    "class": failure_type,
                    "path": f"wafer_images/wm811k/{file_name}",
                    "original_idx": idx
                })
        self.logger.info(f"Saved {len(image_info)} images for WM-811K.")
        return image_info

    def process_mixedwm38_data(self):
        """
        Process the MixedWM38 dataset.
        """
        self.logger.info("Processing MixedWM38 dataset...")

        npz_file = os.path.join(self.raw_data_dir, "MixedWM38.npz")
        if not os.path.exists(npz_file):
            raise FileNotFoundError(f"MixedWM38.npz is not found in {self.raw_data_dir}.")

        data = np.load(npz_file)
        images = data['arr_0']
        labels = data['arr_1']
        self.logger.info(f"Total samples in MixedWM38: {len(labels)}")

        class_counts = defaultdict(int)
        image_info = []
        for idx, (image, label) in enumerate(zip(images, labels)):
            # Find what defect classes are on the wafer map
            active_classes = np.where(label == 1)[0]
            if len(active_classes) == 0:
                class_name = 'Normal'
            # single-defect samples
            elif len(active_classes) == 1:
                class_name = self.mixedwm38_class_mapping[active_classes[0]]
            else:
                continue
            # Skip Near-full and Random classes
            if class_name == "Near-full" or class_name == "Random":
                continue
            file_name = f"{class_name}_{idx:06d}.png"
            file_path = os.path.join(self.wafer_images_dir, "mixedwm38", file_name)

            if self._save_wafer_map_image(image, file_path):
                image_info.append({
                    "file_name": file_name,
                    "class": class_name,
                    "path": f"wafer_images/mixedwm38/{file_name}",
                    "original_idx": idx
                })
                class_counts[class_name] += 1

        self.logger.info(f"Saved {len(image_info)} images for MixedWM38.")
        self.logger.info("Class distribution in MixedWM38:")
        for class_name, count in class_counts.items():
            self.logger.info(f"{class_name}: {count}")
        return image_info

    def create_ssda_splits(self, source_info, target_info, source_name, target_name, n_shots=[1, 3]):
        """
        Create SSDA splits for given source and target datasets.
        """
        self.logger.info(f"Creating SSDA splits for {source_name} to {target_name}...")

        # Group images by class
        source_by_class = defaultdict(list)
        target_by_class = defaultdict(list)
        for info in source_info:
            source_by_class[info['class']].append(info)
        for info in target_info:
            target_by_class[info['class']].append(info)

        # Find common classes
        common_classes = set(source_by_class.keys()) & set(target_by_class.keys())
        self.logger.info(f"Common classes: {common_classes}")

        # Create source labeled file
        source_file = os.path.join(self.wafer_ssda_dir, f"labeled_source_images_{source_name}.txt")
        with open(source_file, 'w') as f:
            for class_name in common_classes:
                for info in source_by_class[class_name]:
                    class_idx = CLASS_INDEX[class_name]
                    f.write(f"{info['path']} {class_idx}\n")
        self.logger.info(f"Created source file: {source_file}")

        # Create target files for each n_shot
        for n_shot in n_shots:
            self.logger.info(f"\nCreating target files for {n_shot}-shot...")

            # Split data for labeled, unlabeled and validation
            labeled_samples = []
            unlabeled_samples = []
            val_samples = []

            for class_name in common_classes:
                class_samples = target_by_class[class_name]
                class_idx = CLASS_INDEX[class_name]
                if len(class_samples) < n_shot + VALIDATION_SAMPLES_PER_CLASS:
                    self.logger.info(f"Warning: {class_name} has only {len(class_samples)} samples, need at least {n_shot + 2}")
                    continue

                np.random.seed(SEED)
                shuffled_samples = np.random.permutation(class_samples)

                # Labeled samples
                for sample in shuffled_samples[:n_shot]:
                    labeled_samples.append((sample['path'], class_idx))

                # Validation samples
                for sample in shuffled_samples[n_shot:n_shot + VALIDATION_SAMPLES_PER_CLASS]:
                    val_samples.append((sample['path'], class_idx))

                # Unlabeled samples
                for sample in shuffled_samples[n_shot + VALIDATION_SAMPLES_PER_CLASS:]:
                    unlabeled_samples.append((sample['path'], class_idx))
            files_to_create = [
                (f"labeled_target_images_{target_name}_{n_shot}.txt", labeled_samples),
                (f"unlabeled_target_images_{target_name}_{n_shot}.txt", unlabeled_samples),
                (f"val_target_images_{target_name}_{n_shot}.txt", val_samples),
            ]
            for file_name, samples in files_to_create:
                file_path = os.path.join(self.wafer_ssda_dir, file_name)
                with open(file_path, 'w') as f:
                    for path, class_idx in samples:
                        f.write(f"{path} {class_idx}\n")
                self.logger.info(f"Created file: {file_path} with {len(samples)} samples.")

    def run_preprocessing(self):
        """
        Run preprocessing pipeline for WM-811K and MixedWM38 datasets.
        """
        print("Starting preprocessing of wafer map datasets...")
        wm811k_info = self.process_wm811k_data()
        mixedwm38_info = self.process_mixedwm38_data()
        self.create_ssda_splits(wm811k_info, mixedwm38_info, "wm811k", "mixedwm38", n_shots=[1, 3])
        self.create_ssda_splits(mixedwm38_info, wm811k_info, "mixedwm38", "wm811k", n_shots=[1, 3])

        print("\nPreprocessing completed.")


if __name__ == "__main__":
    processor = WaferDataProcessor()
    processor.run_preprocessing()
    
