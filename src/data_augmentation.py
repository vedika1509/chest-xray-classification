"""
Data augmentation module for Chest X-Ray images.
Implements conservative augmentation strategies suitable for medical imaging.
"""

from torchvision import transforms


def get_training_augmentation(image_size=300):
    """
    Get augmentation transforms for training.
    Uses conservative augmentations to preserve diagnostic features.
    Slightly more aggressive than before to reduce overfitting.
    
    Args:
        image_size: Target image size
    
    Returns:
        torchvision.transforms.Compose object
    """
    return transforms.Compose([
        transforms.Resize((image_size, image_size)),
        transforms.RandomHorizontalFlip(p=0.5),
        transforms.RandomRotation(degrees=15),  # Increased from 10 to 15
        transforms.ColorJitter(brightness=0.25, contrast=0.25, saturation=0.1),  # Added saturation, increased brightness/contrast
        transforms.RandomAffine(degrees=0, translate=(0.05, 0.05)),  # Small translation
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406], 
                          std=[0.229, 0.224, 0.225])
    ])


def get_validation_augmentation(image_size=300):
    """
    Get transforms for validation/test (no augmentation).
    
    Args:
        image_size: Target image size
    
    Returns:
        torchvision.transforms.Compose object
    """
    return transforms.Compose([
        transforms.Resize((image_size, image_size)),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406], 
                          std=[0.229, 0.224, 0.225])
    ])

