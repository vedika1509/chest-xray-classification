"""
Explainability module for Chest X-Ray classification model.
Implements Grad-CAM and Integrated Gradients for model interpretability.
"""

import torch
import torch.nn.functional as F
import numpy as np
from PIL import Image
import matplotlib.pyplot as plt
from captum.attr import IntegratedGradients, GradientShap
from captum.attr import visualization as viz

from model import create_model
from data_augmentation import get_validation_augmentation


class ModelExplainer:
    """Class for explaining model predictions."""
    
    def __init__(self, model, device):
        """
        Initialize explainer.
        
        Args:
            model: Trained model
            device: Device to run on
        """
        self.model = model
        self.device = device
        self.transform = get_validation_augmentation()
        self.class_names = ['Normal', 'Abnormal']
        
        # Initialize explainability methods
        self.integrated_gradients = IntegratedGradients(self.model)
        self.gradient_shap = GradientShap(self.model)
    
    def preprocess_image(self, image_path):
        """
        Preprocess image for model input.
        
        Args:
            image_path: Path to image file
        
        Returns:
            Preprocessed tensor and original image
        """
        # Load image
        image = Image.open(image_path).convert('RGB')
        original_image = np.array(image)
        
        # Transform
        image_tensor = self.transform(image).unsqueeze(0).to(self.device)
        image_tensor.requires_grad = True
        
        return image_tensor, original_image
    
    def predict(self, image_tensor):
        """
        Get model prediction.
        
        Args:
            image_tensor: Preprocessed image tensor
        
        Returns:
            Prediction, confidence, and probabilities
        """
        with torch.no_grad():
            outputs = self.model(image_tensor)
            probs = F.softmax(outputs, dim=1)
            _, pred = torch.max(outputs, 1)
        
        prediction = self.class_names[pred.item()]
        confidence = probs[0][pred.item()].item()
        probabilities = {
            'Normal': probs[0][0].item(),
            'Abnormal': probs[0][1].item()
        }
        
        return prediction, confidence, probabilities, pred.item()
    
    def compute_gradcam(self, image_tensor, target_class=None):
        """
        Compute Grad-CAM attribution.
        
        Args:
            image_tensor: Preprocessed image tensor
            target_class: Target class for attribution (None for predicted class)
        
        Returns:
            Grad-CAM heatmap
        """
        # Get model prediction
        outputs = self.model(image_tensor)
        if target_class is None:
            target_class = outputs.argmax(dim=1).item()
        
        # Get gradients
        self.model.zero_grad()
        outputs[0, target_class].backward()
        
        # Get feature maps from the last convolutional layer
        # EfficientNet-B3 structure: features -> avgpool -> classifier
        feature_maps = None
        gradients = None
        
        def hook_fn(module, input, output):
            nonlocal feature_maps
            feature_maps = output
        
        def grad_hook_fn(module, grad_input, grad_output):
            nonlocal gradients
            gradients = grad_output[0]
        
        # Register hooks on the last feature layer
        handle_forward = self.model.backbone.features[-1].register_forward_hook(hook_fn)
        handle_backward = self.model.backbone.features[-1].register_backward_hook(grad_hook_fn)
        
        # Forward and backward pass
        outputs = self.model(image_tensor)
        loss = outputs[0, target_class]
        loss.backward()
        
        # Remove hooks
        handle_forward.remove()
        handle_backward.remove()
        
        if feature_maps is None or gradients is None:
            # Fallback: use a simpler approach
            return self._simple_gradcam(image_tensor, target_class)
        
        # Compute Grad-CAM
        weights = torch.mean(gradients, dim=(2, 3), keepdim=True)
        cam = torch.sum(weights * feature_maps, dim=1, keepdim=True)
        cam = F.relu(cam)
        cam = F.interpolate(cam, size=(300, 300), mode='bilinear', align_corners=False)
        cam = cam.squeeze().detach().cpu().numpy()
        cam = (cam - cam.min()) / (cam.max() - cam.min() + 1e-8)
        
        return cam
    
    def _simple_gradcam(self, image_tensor, target_class):
        """Simplified Grad-CAM implementation."""
        image_tensor.requires_grad = True
        outputs = self.model(image_tensor)
        loss = outputs[0, target_class]
        loss.backward()
        
        # Get gradients
        gradients = image_tensor.grad
        gradients = gradients.abs()
        gradients = gradients.squeeze().detach().cpu().numpy()
        
        # Normalize
        gradcam = np.mean(gradients, axis=0)
        gradcam = (gradcam - gradcam.min()) / (gradcam.max() - gradcam.min() + 1e-8)
        
        return gradcam
    
    def compute_integrated_gradients(self, image_tensor, target_class=None):
        """
        Compute Integrated Gradients attribution.
        
        Args:
            image_tensor: Preprocessed image tensor
            target_class: Target class for attribution (None for predicted class)
        
        Returns:
            Integrated gradients attribution
        """
        if target_class is None:
            with torch.no_grad():
                outputs = self.model(image_tensor)
                target_class = outputs.argmax(dim=1).item()
        
        # Compute integrated gradients
        attributions = self.integrated_gradients.attribute(
            image_tensor,
            target=target_class,
            n_steps=50
        )
        
        # Convert to numpy and aggregate across channels
        attributions = attributions.squeeze().detach().cpu().numpy()
        attributions = np.mean(attributions, axis=0)
        
        # Normalize
        attributions = (attributions - attributions.min()) / (attributions.max() - attributions.min() + 1e-8)
        
        return attributions
    
    def visualize_attribution(self, original_image, attribution, prediction, confidence, 
                             true_label=None, save_path=None):
        """
        Visualize attribution with overlay on original image.
        
        Args:
            original_image: Original image as numpy array
            attribution: Attribution heatmap
            prediction: Model prediction
            confidence: Prediction confidence
            true_label: True label (optional)
            save_path: Path to save visualization
        """
        fig, axes = plt.subplots(1, 3, figsize=(15, 5))
        
        # Original image
        axes[0].imshow(original_image)
        axes[0].set_title('Original Image')
        axes[0].axis('off')
        
        # Attribution heatmap
        im = axes[1].imshow(attribution, cmap='jet', alpha=0.8)
        axes[1].set_title('Attribution Heatmap')
        axes[1].axis('off')
        plt.colorbar(im, ax=axes[1])
        
        # Overlay
        axes[2].imshow(original_image)
        axes[2].imshow(attribution, cmap='jet', alpha=0.5, interpolation='bilinear')
        axes[2].set_title('Overlay')
        axes[2].axis('off')
        
        # Add prediction text
        title = f"Prediction: {prediction}\nConfidence: {confidence:.4f}"
        if true_label is not None:
            title += f"\nTrue Label: {true_label}"
            if prediction != true_label:
                title += " (INCORRECT)"
            else:
                title += " (CORRECT)"
        
        fig.suptitle(title, fontsize=12, y=1.02)
        plt.tight_layout()
        
        if save_path:
            plt.savefig(save_path, dpi=300, bbox_inches='tight')
            print(f"Visualization saved to {save_path}")
        else:
            plt.show()
        
        plt.close()
    
    def explain_image(self, image_path, method='gradcam', target_class=None, save_path=None):
        """
        Explain a single image.
        
        Args:
            image_path: Path to image file
            method: Explanation method ('gradcam' or 'integrated_gradients')
            target_class: Target class for explanation
            save_path: Path to save visualization
        
        Returns:
            Dictionary with explanation results
        """
        # Preprocess
        image_tensor, original_image = self.preprocess_image(image_path)
        
        # Predict
        prediction, confidence, probabilities, pred_class = self.predict(image_tensor)
        
        # Compute attribution
        if method == 'gradcam':
            attribution = self.compute_gradcam(image_tensor, target_class)
        elif method == 'integrated_gradients':
            attribution = self.compute_integrated_gradients(image_tensor, target_class)
        else:
            raise ValueError(f"Unknown method: {method}")
        
        # Visualize
        self.visualize_attribution(
            original_image,
            attribution,
            prediction,
            confidence,
            save_path=save_path
        )
        
        return {
            'image_path': image_path,
            'prediction': prediction,
            'confidence': confidence,
            'probabilities': probabilities,
            'attribution': attribution
        }


if __name__ == "__main__":
    # Example usage
    import sys
    
    if len(sys.argv) < 3:
        print("Usage: python explainability.py <model_path> <image_path> [save_path]")
        sys.exit(1)
    
    model_path = sys.argv[1]
    image_path = sys.argv[2]
    save_path = sys.argv[3] if len(sys.argv) > 3 else None
    
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    
    # Load model
    model = create_model(num_classes=2, dropout_rate=0.5, pretrained=False)
    checkpoint = torch.load(model_path, map_location=device)
    model.load_state_dict(checkpoint['model_state_dict'])
    model = model.to(device)
    model.eval()
    
    # Create explainer
    explainer = ModelExplainer(model, device)
    
    # Explain image
    result = explainer.explain_image(image_path, method='gradcam', save_path=save_path)
    print(f"\nPrediction: {result['prediction']}")
    print(f"Confidence: {result['confidence']:.4f}")

