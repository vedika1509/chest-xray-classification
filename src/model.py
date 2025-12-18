"""
Model architecture module for Chest X-Ray classification.
Uses EfficientNet-B3 as the base model with binary classification head.
"""

import torch
import torch.nn as nn
from torchvision import models

# Handle both old and new torchvision versions
try:
    from torchvision.models import EfficientNet_B3_Weights
    WEIGHTS_AVAILABLE = True
except ImportError:
    WEIGHTS_AVAILABLE = False


class ChestXRayClassifier(nn.Module):
    """
    EfficientNet-B3 based classifier for chest X-ray images.
    """
    
    def __init__(self, num_classes=2, dropout_rate=0.5, pretrained=True):
        """
        Args:
            num_classes: Number of output classes (2 for binary classification)
            dropout_rate: Dropout rate before final layer
            pretrained: Whether to use pretrained ImageNet weights
        """
        super(ChestXRayClassifier, self).__init__()
        
        # Load pretrained EfficientNet-B3
        if pretrained:
            if WEIGHTS_AVAILABLE:
                self.backbone = models.efficientnet_b3(weights=EfficientNet_B3_Weights.IMAGENET1K_V1)
            else:
                # Fallback for older torchvision versions
                self.backbone = models.efficientnet_b3(pretrained=True)
        else:
            if WEIGHTS_AVAILABLE:
                self.backbone = models.efficientnet_b3(weights=None)
            else:
                self.backbone = models.efficientnet_b3(pretrained=False)
        
        # Get the number of features from the classifier
        num_features = self.backbone.classifier[1].in_features
        
        # Replace the classifier with our custom binary classifier
        self.backbone.classifier = nn.Sequential(
            nn.Dropout(p=dropout_rate),
            nn.Linear(num_features, num_classes)
        )
        
        # Freeze early layers for fine-tuning
        self._freeze_early_layers()
    
    def _freeze_early_layers(self, freeze_ratio=0.5):
        """
        Freeze early layers of the backbone for fine-tuning.
        
        Args:
            freeze_ratio: Proportion of layers to freeze (0.5 = freeze first half)
        """
        # Get all layers
        all_layers = list(self.backbone.features.children())
        num_layers = len(all_layers)
        freeze_until = int(num_layers * freeze_ratio)
        
        # Freeze early layers
        for i, layer in enumerate(all_layers[:freeze_until]):
            for param in layer.parameters():
                param.requires_grad = False
    
    def unfreeze_all(self):
        """Unfreeze all layers for full fine-tuning."""
        for param in self.backbone.parameters():
            param.requires_grad = True
    
    def forward(self, x):
        """
        Forward pass.
        
        Args:
            x: Input tensor of shape (batch_size, 3, 300, 300)
        
        Returns:
            Logits tensor of shape (batch_size, num_classes)
        """
        return self.backbone(x)
    
    def get_features(self, x):
        """
        Extract features before classification head.
        
        Args:
            x: Input tensor
        
        Returns:
            Feature tensor
        """
        # Extract features using the backbone
        x = self.backbone.features(x)
        x = self.backbone.avgpool(x)
        x = torch.flatten(x, 1)
        return x


def create_model(num_classes=2, dropout_rate=0.5, pretrained=True):
    """
    Factory function to create a ChestXRayClassifier model.
    
    Args:
        num_classes: Number of output classes
        dropout_rate: Dropout rate
        pretrained: Whether to use pretrained weights
    
    Returns:
        ChestXRayClassifier instance
    """
    model = ChestXRayClassifier(
        num_classes=num_classes,
        dropout_rate=dropout_rate,
        pretrained=pretrained
    )
    return model


if __name__ == "__main__":
    # Test model creation
    print("Testing model creation...")
    
    model = create_model(num_classes=2, dropout_rate=0.5, pretrained=True)
    
    # Count parameters
    total_params = sum(p.numel() for p in model.parameters())
    trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    
    print(f"Total parameters: {total_params:,}")
    print(f"Trainable parameters: {trainable_params:,}")
    
    # Test forward pass
    dummy_input = torch.randn(1, 3, 300, 300)
    output = model(dummy_input)
    print(f"Output shape: {output.shape}")
    print("Model created successfully!")

