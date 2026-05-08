"""
Dataset loading and preprocessing for retinal images
Supports EyePACS, APTOS, and Messidor datasets
"""
import torch
from torch.utils.data import Dataset, DataLoader
import torchvision.transforms as transforms
import albumentations as A
from albumentations.pytorch import ToTensorV2
import cv2
import numpy as np
from pathlib import Path
from PIL import Image
import pandas as pd
import logging

logger = logging.getLogger(__name__)


class RetinalImageDataset(Dataset):
    """
    Generic dataset for retinal fundus images
    """
    def __init__(self, image_paths, labels, augment=False, image_size=512):
        """
        Args:
            image_paths: List of image file paths
            labels: List of labels (0-4)
            augment: Whether to apply augmentation
            image_size: Target image size
        """
        self.image_paths = image_paths
        self.labels = labels
        self.image_size = image_size
        
        # Define augmentation pipeline
        if augment:
            self.transform = A.Compose([
                A.Resize(image_size, image_size),
                A.HorizontalFlip(p=0.5),
                A.VerticalFlip(p=0.5),
                A.Rotate(limit=30, p=0.7),
                A.GaussNoise(p=0.2),
                A.GaussianBlur(p=0.2),
                A.Brightness(limit=0.2, p=0.5),
                A.Contrast(limit=0.2, p=0.5),
                A.ShiftScaleRotate(shift_limit=0.1, scale_limit=0.2, rotate_limit=30, p=0.7),
                A.CoarseDropout(max_holes=8, max_height=32, max_width=32, p=0.3),
                A.Normalize(
                    mean=[0.485, 0.456, 0.406],
                    std=[0.229, 0.224, 0.225],
                ),
                ToTensorV2(),
            ], p=1.0)
        else:
            self.transform = A.Compose([
                A.Resize(image_size, image_size),
                A.Normalize(
                    mean=[0.485, 0.456, 0.406],
                    std=[0.229, 0.224, 0.225],
                ),
                ToTensorV2(),
            ], p=1.0)
        
        logger.info(f"Dataset initialized with {len(self)} samples")
    
    def __len__(self):
        return len(self.image_paths)
    
    def __getitem__(self, idx):
        # Load image
        image_path = self.image_paths[idx]
        image = cv2.imread(str(image_path))
        
        if image is None:
            logger.warning(f"Failed to load image: {image_path}")
            # Return blank image
            image = np.zeros((self.image_size, self.image_size, 3), dtype=np.uint8)
        else:
            image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
        
        # Apply augmentation
        transformed = self.transform(image=image)
        image = transformed['image']
        
        # Get label
        label = self.labels[idx]
        
        return image, torch.tensor(label, dtype=torch.long)


class EyePACSDataset(Dataset):
    """
    EyePACS dataset loader
    Expects directory structure:
    data/eyepacs/
        ├── images/
        │   ├── 0_left.jpeg
        │   ├── 0_right.jpeg
        │   └── ...
        └── trainLabels.csv (id_code, diabetic_retinopathy_grade)
    """
    def __init__(self, root_dir, csv_file, image_size=512, augment=False):
        self.root_dir = Path(root_dir)
        self.image_size = image_size
        
        # Read CSV
        df = pd.read_csv(csv_file)
        self.image_paths = [self.root_dir / "images" / f"{idx}_left.jpeg" for idx in df['id_code']]
        self.labels = df['diabetic_retinopathy_grade'].values.tolist()
        
        # Filter out missing files
        valid_indices = []
        for i, path in enumerate(self.image_paths):
            if path.exists():
                valid_indices.append(i)
        
        self.image_paths = [self.image_paths[i] for i in valid_indices]
        self.labels = [self.labels[i] for i in valid_indices]
        
        logger.info(f"EyePACS dataset: {len(self.image_paths)} valid images out of {len(df)}")
        
        # Setup augmentation
        if augment:
            self.transform = A.Compose([
                A.Resize(image_size, image_size),
                A.HorizontalFlip(p=0.5),
                A.VerticalFlip(p=0.5),
                A.Rotate(limit=30, p=0.7),
                A.GaussNoise(p=0.2),
                A.Brightness(limit=0.2, p=0.5),
                A.Contrast(limit=0.2, p=0.5),
                A.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
                ToTensorV2(),
            ])
        else:
            self.transform = A.Compose([
                A.Resize(image_size, image_size),
                A.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
                ToTensorV2(),
            ])
    
    def __len__(self):
        return len(self.image_paths)
    
    def __getitem__(self, idx):
        image = cv2.imread(str(self.image_paths[idx]))
        image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
        
        transformed = self.transform(image=image)
        image = transformed['image']
        label = torch.tensor(self.labels[idx], dtype=torch.long)
        
        return image, label


def create_dummy_dataset(num_samples=100, image_size=512, num_classes=5, batch_size=32):
    """
    Create dummy dataset for testing
    """
    # Generate random image paths (dummy)
    image_paths = [f"dummy_image_{i}.jpg" for i in range(num_samples)]
    labels = np.random.randint(0, num_classes, num_samples)
    
    dataset = RetinalImageDataset(image_paths, labels, augment=True, image_size=image_size)
    
    # Replace __getitem__ to generate random images
    original_getitem = dataset.__getitem__
    
    def dummy_getitem(idx):
        # Generate random image
        image = np.random.randint(0, 255, (image_size, image_size, 3), dtype=np.uint8)
        transformed = dataset.transform(image=image)
        image = transformed['image']
        label = dataset.labels[idx]
        return image, torch.tensor(label, dtype=torch.long)
    
    dataset.__getitem__ = dummy_getitem
    
    dataloader = DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=True,
        num_workers=0,
    )
    
    return dataloader


if __name__ == "__main__":
    # Test with dummy data
    print("Creating dummy dataloader...")
    dataloader = create_dummy_dataset(num_samples=100, batch_size=4)
    
    for images, labels in dataloader:
        print(f"Batch images shape: {images.shape}")
        print(f"Batch labels shape: {labels.shape}")
        print(f"Labels: {labels}")
        break
