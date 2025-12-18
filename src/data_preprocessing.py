"""
Data preprocessing module for Chest X-Ray classification.
Handles loading metadata, mapping labels, and creating train/val/test splits.
"""

import os
import pandas as pd
import numpy as np
from PIL import Image
from sklearn.model_selection import train_test_split
from torch.utils.data import Dataset
import torch
from torchvision import transforms


class ChestXRayDataset(Dataset):
    """Custom dataset class for chest X-ray images."""
    
    def __init__(self, image_paths, labels, transform=None):
        """
        Args:
            image_paths: List of paths to image files
            labels: List of labels (0=Normal, 1=Abnormal)
            transform: Optional transform to be applied on images
        """
        self.image_paths = image_paths
        self.labels = labels
        self.transform = transform
    
    def __len__(self):
        return len(self.image_paths)
    
    def __getitem__(self, idx):
        img_path = self.image_paths[idx]
        label = self.labels[idx]
        
        # Load image
        try:
            image = Image.open(img_path).convert('RGB')
        except Exception as e:
            print(f"Error loading image {img_path}: {e}")
            # Return a black image as fallback
            image = Image.new('RGB', (224, 224), color='black')
        
        # Apply transforms
        if self.transform:
            image = self.transform(image)
        
        return image, torch.tensor(label, dtype=torch.long)


def load_metadata(metadata_path='metadata.csv', image_dir='covid19'):
    """
    Load metadata and filter valid samples.
    
    Args:
        metadata_path: Path to metadata CSV file
        image_dir: Directory containing images
    
    Returns:
        DataFrame with valid samples
    """
    df = pd.read_csv(metadata_path)
    
    # Filter rows with valid pcr_test values
    df = df[df['pcr_test'].notna()]
    df = df[df['pcr_test'].isin(['positive', 'negative'])]
    
    # Map labels: positive -> Abnormal (1), negative -> Normal (0)
    df['label'] = df['pcr_test'].map({'positive': 1, 'negative': 0})
    
    # Build full image paths
    df['image_path'] = df['filename'].apply(
        lambda x: os.path.join(image_dir, x)
    )
    
    # Filter out images that don't exist
    df['image_exists'] = df['image_path'].apply(os.path.exists)
    df = df[df['image_exists'] == True]
    
    print(f"Loaded {len(df)} valid samples")
    print(f"Class distribution:")
    print(df['pcr_test'].value_counts())
    
    return df


def create_data_splits(df, train_ratio=0.7, val_ratio=0.15, test_ratio=0.15, random_state=42):
    """
    Create stratified train/validation/test splits.
    
    Args:
        df: DataFrame with image paths and labels
        train_ratio: Proportion of data for training
        val_ratio: Proportion of data for validation
        test_ratio: Proportion of data for testing
        random_state: Random seed for reproducibility
    
    Returns:
        Three DataFrames: train_df, val_df, test_df
    """
    assert abs(train_ratio + val_ratio + test_ratio - 1.0) < 1e-6, "Ratios must sum to 1.0"
    
    # First split: separate train from (val + test)
    train_df, temp_df = train_test_split(
        df,
        test_size=(val_ratio + test_ratio),
        stratify=df['label'],
        random_state=random_state
    )
    
    # Second split: separate val from test
    val_size = val_ratio / (val_ratio + test_ratio)
    val_df, test_df = train_test_split(
        temp_df,
        test_size=(1 - val_size),
        stratify=temp_df['label'],
        random_state=random_state
    )
    
    print(f"\nData splits:")
    print(f"Train: {len(train_df)} samples")
    print(f"  - Normal: {len(train_df[train_df['label'] == 0])}")
    print(f"  - Abnormal: {len(train_df[train_df['label'] == 1])}")
    print(f"Validation: {len(val_df)} samples")
    print(f"  - Normal: {len(val_df[val_df['label'] == 0])}")
    print(f"  - Abnormal: {len(val_df[val_df['label'] == 1])}")
    print(f"Test: {len(test_df)} samples")
    print(f"  - Normal: {len(test_df[test_df['label'] == 0])}")
    print(f"  - Abnormal: {len(test_df[test_df['label'] == 1])}")
    
    return train_df, val_df, test_df


def get_image_transforms(image_size=300, is_training=False):
    """
    Get image transforms for preprocessing.
    
    Args:
        image_size: Target image size (EfficientNet-B3 uses 300x300)
        is_training: Whether transforms are for training (includes augmentation)
    
    Returns:
        torchvision.transforms.Compose object
    """
    if is_training:
        # Training transforms with augmentation
        transform = transforms.Compose([
            transforms.Resize((image_size, image_size)),
            transforms.RandomHorizontalFlip(p=0.5),
            transforms.RandomRotation(degrees=10),
            transforms.ColorJitter(brightness=0.2, contrast=0.2),
            transforms.ToTensor(),
            transforms.Normalize(mean=[0.485, 0.456, 0.406], 
                               std=[0.229, 0.224, 0.225])
        ])
    else:
        # Validation/test transforms (no augmentation)
        transform = transforms.Compose([
            transforms.Resize((image_size, image_size)),
            transforms.ToTensor(),
            transforms.Normalize(mean=[0.485, 0.456, 0.406], 
                               std=[0.229, 0.224, 0.225])
        ])
    
    return transform


if __name__ == "__main__":
    # Test the preprocessing pipeline
    print("Testing data preprocessing...")
    
    # Load metadata
    df = load_metadata()
    
    # Create splits
    train_df, val_df, test_df = create_data_splits(df)
    
    # Save splits to CSV for reference
    train_df.to_csv('data/train_split.csv', index=False)
    val_df.to_csv('data/val_split.csv', index=False)
    test_df.to_csv('data/test_split.csv', index=False)
    
    print("\nData splits saved to data/ directory")

