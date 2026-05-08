"""
Kaggle Dataset Handler for Retinal Disease Detection
Downloads and processes the retinal-disease-detection dataset from Kaggle
"""
import os
import logging
from pathlib import Path
import pandas as pd
import numpy as np

try:
    import kagglehub
except ImportError:
    print("Please install kagglehub: pip install kagglehub")
    print("Also set Kaggle API credentials in ~/.kaggle/kaggle.json")
    kagglehub = None

logger = logging.getLogger(__name__)

# Dataset info
KAGGLE_DATASET = "mohamedabdalkader/retinal-disease-detection"
KAGGLE_DATASET_PATH = None


def download_kaggle_dataset(force=False):
    """
    Download retinal disease detection dataset from Kaggle
    
    Returns:
        Path to downloaded dataset
    """
    global KAGGLE_DATASET_PATH
    
    if kagglehub is None:
        raise ImportError("kagglehub not installed. Run: pip install kagglehub")
    
    try:
        logger.info(f"Downloading dataset: {KAGGLE_DATASET}")
        path = kagglehub.dataset_download(KAGGLE_DATASET, force=force)
        logger.info(f"Dataset downloaded to: {path}")
        KAGGLE_DATASET_PATH = path
        return path
    except Exception as e:
        logger.error(f"Failed to download dataset: {e}")
        raise


def explore_dataset(dataset_path):
    """
    Explore and understand dataset structure
    
    Args:
        dataset_path: Path to dataset
    
    Returns:
        Dictionary with dataset information
    """
    dataset_path = Path(dataset_path)
    
    logger.info("Exploring dataset structure...")
    
    # List contents
    contents = list(dataset_path.rglob('*'))
    files = [f for f in contents if f.is_file()]
    folders = [f for f in contents if f.is_dir()]
    
    logger.info(f"Total files: {len(files)}")
    logger.info(f"Total folders: {len(folders)}")
    
    # Find image directories and CSV files
    image_extensions = {'.jpg', '.jpeg', '.png', '.tiff', '.bmp'}
    image_files = [f for f in files if f.suffix.lower() in image_extensions]
    csv_files = [f for f in files if f.suffix.lower() == '.csv']
    
    logger.info(f"Image files found: {len(image_files)}")
    logger.info(f"CSV files found: {len(csv_files)}")
    
    # Log sample files
    if image_files[:5]:
        logger.info("Sample image files:")
        for f in image_files[:5]:
            logger.info(f"  - {f.relative_to(dataset_path)}")
    
    if csv_files:
        logger.info("CSV files found:")
        for f in csv_files:
            logger.info(f"  - {f.relative_to(dataset_path)}")
            # Read and display CSV info
            try:
                df = pd.read_csv(f)
                logger.info(f"    Shape: {df.shape}")
                logger.info(f"    Columns: {list(df.columns)}")
                if len(df) > 0:
                    logger.info(f"    First row: {df.iloc[0].to_dict()}")
            except Exception as e:
                logger.warning(f"    Could not read CSV: {e}")
    
    # Try to find disease distribution
    disease_counts = {}
    for csv_file in csv_files:
        try:
            df = pd.read_csv(csv_file)
            # Look for disease/label columns
            for col in df.columns:
                if 'disease' in col.lower() or 'label' in col.lower() or 'class' in col.lower():
                    if df[col].dtype == 'object' or df[col].dtype == 'int64':
                        counts = df[col].value_counts().to_dict()
                        disease_counts[col] = counts
                        logger.info(f"Disease distribution in '{col}':")
                        for disease, count in counts.items():
                            logger.info(f"    {disease}: {count}")
        except Exception as e:
            logger.warning(f"Could not analyze {csv_file}: {e}")
    
    return {
        'total_files': len(files),
        'image_files': len(image_files),
        'csv_files': len(csv_files),
        'disease_distribution': disease_counts,
    }


def prepare_dataset_splits(dataset_path, train_split=0.7, val_split=0.15, test_split=0.15):
    """
    Prepare train/val/test splits from Kaggle dataset
    
    Args:
        dataset_path: Path to dataset
        train_split: Training data percentage (0.7 = 70%)
        val_split: Validation data percentage (0.15 = 15%)
        test_split: Test data percentage (0.15 = 15%)
    
    Returns:
        Tuple of (train_images, train_labels, val_images, val_labels, test_images, test_labels)
    """
    dataset_path = Path(dataset_path)
    
    logger.info("Preparing dataset splits...")
    
    # Find all images and their labels
    image_extensions = {'.jpg', '.jpeg', '.png', '.tiff', '.bmp'}
    all_files = list(dataset_path.rglob('*'))
    image_files = [f for f in all_files if f.suffix.lower() in image_extensions]
    
    logger.info(f"Total images found: {len(image_files)}")
    
    # Try to find labels from directory names or CSV
    labels = {}
    
    # Method 1: Extract labels from directory structure (e.g., diabetic_retinopathy/image1.jpg)
    disease_mapping = {
        'normal': 0,
        'diabetic': 1,
        'diabetic_retinopathy': 1,
        'amd': 2,
        'age_related_macular_degeneration': 2,
        'glaucoma': 3,
        'retinal_detachment': 4,
        'detachment': 4,
    }
    
    for img_file in image_files:
        # Get parent directory names as potential labels
        parent_dirs = [p.name.lower() for p in img_file.parents]
        
        label = None
        for disease_name, disease_id in disease_mapping.items():
            if disease_name in parent_dirs:
                label = disease_id
                break
        
        if label is not None:
            labels[str(img_file)] = label
        else:
            # Default to "normal" if no disease detected
            labels[str(img_file)] = 0
    
    logger.info(f"Labels assigned: {len(labels)}")
    
    # Method 2: Check for CSV with labels
    csv_files = list(dataset_path.rglob('*.csv'))
    for csv_file in csv_files:
        try:
            df = pd.read_csv(csv_file)
            
            # Find image path column and label column
            image_col = None
            label_col = None
            
            for col in df.columns:
                if 'image' in col.lower() or 'filename' in col.lower() or 'path' in col.lower():
                    image_col = col
                if 'disease' in col.lower() or 'label' in col.lower() or 'class' in col.lower():
                    label_col = col
            
            if image_col and label_col:
                logger.info(f"Found labels in CSV: {csv_file.name}")
                for _, row in df.iterrows():
                    img_path = row[image_col]
                    label = row[label_col]
                    
                    # Map string labels to integers
                    if isinstance(label, str):
                        label_lower = label.lower()
                        for disease_name, disease_id in disease_mapping.items():
                            if disease_name in label_lower:
                                label = disease_id
                                break
                    
                    # Find matching image file
                    for img_file in image_files:
                        if img_path in str(img_file) or img_file.name == img_path:
                            labels[str(img_file)] = label
                            break
        except Exception as e:
            logger.warning(f"Could not process CSV {csv_file}: {e}")
    
    # Create train/val/test split
    image_paths = list(labels.keys())
    image_labels = [labels[p] for p in image_paths]
    
    np.random.seed(42)
    indices = np.random.permutation(len(image_paths))
    
    train_size = int(len(indices) * train_split)
    val_size = int(len(indices) * val_split)
    
    train_indices = indices[:train_size]
    val_indices = indices[train_size:train_size + val_size]
    test_indices = indices[train_size + val_size:]
    
    train_images = [image_paths[i] for i in train_indices]
    train_labels = [image_labels[i] for i in train_indices]
    
    val_images = [image_paths[i] for i in val_indices]
    val_labels = [image_labels[i] for i in val_indices]
    
    test_images = [image_paths[i] for i in test_indices]
    test_labels = [image_labels[i] for i in test_indices]
    
    logger.info(f"Train: {len(train_images)}, Val: {len(val_images)}, Test: {len(test_images)}")
    
    # Log label distribution
    unique_train = np.unique(train_labels, return_counts=True)
    logger.info("Training set label distribution:")
    disease_names = {0: "Normal", 1: "Diabetic Retinopathy", 2: "AMD", 3: "Glaucoma", 4: "Retinal Detachment"}
    for label, count in zip(unique_train[0], unique_train[1]):
        logger.info(f"  {disease_names.get(label, f'Class {label}')}: {count}")
    
    return train_images, train_labels, val_images, val_labels, test_images, test_labels


if __name__ == "__main__":
    # Setup logging
    logging.basicConfig(level=logging.INFO)
    
    # Download dataset
    print("Downloading retinal disease detection dataset from Kaggle...")
    dataset_path = download_kaggle_dataset()
    
    print("\nExploring dataset...")
    info = explore_dataset(dataset_path)
    
    print("\nPreparing splits...")
    train_imgs, train_lbls, val_imgs, val_lbls, test_imgs, test_lbls = prepare_dataset_splits(dataset_path)
    
    print(f"\n✓ Dataset ready for training!")
    print(f"  Train: {len(train_imgs)} images")
    print(f"  Val: {len(val_imgs)} images")
    print(f"  Test: {len(test_imgs)} images")
