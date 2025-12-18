"""
Inference script for Chest X-Ray classification.
Can process single images or batches of images.
"""

import os
import argparse
import torch
from PIL import Image
import numpy as np

from data_augmentation import get_validation_augmentation
from model import create_model


class ChestXRayInference:
    """Inference class for chest X-ray classification."""
    
    def __init__(self, model_path, device=None):
        """
        Initialize inference model.
        
        Args:
            model_path: Path to trained model checkpoint
            device: Device to run inference on (None for auto-detect)
        """
        if device is None:
            self.device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        else:
            self.device = device
        
        # Load model
        self.model = create_model(num_classes=2, dropout_rate=0.5, pretrained=False)
        checkpoint = torch.load(model_path, map_location=self.device)
        self.model.load_state_dict(checkpoint['model_state_dict'])
        self.model = self.model.to(self.device)
        self.model.eval()
        
        # Transform
        self.transform = get_validation_augmentation()
        
        # Class names
        self.class_names = ['Normal', 'Abnormal']
        
        print(f"Model loaded from {model_path}")
        print(f"Using device: {self.device}")
    
    def predict_image(self, image_path):
        """
        Predict class for a single image.
        
        Args:
            image_path: Path to image file
        
        Returns:
            dict with 'prediction', 'confidence', 'probabilities'
        """
        # Load and preprocess image
        try:
            image = Image.open(image_path).convert('RGB')
        except Exception as e:
            raise ValueError(f"Error loading image {image_path}: {e}")
        
        # Transform
        image_tensor = self.transform(image).unsqueeze(0).to(self.device)
        
        # Predict
        with torch.no_grad():
            outputs = self.model(image_tensor)
            probs = torch.softmax(outputs, dim=1)
            _, pred = torch.max(outputs, 1)
        
        # Get results
        prediction = self.class_names[pred.item()]
        confidence = probs[0][pred.item()].item()
        probabilities = {
            'Normal': probs[0][0].item(),
            'Abnormal': probs[0][1].item()
        }
        
        return {
            'prediction': prediction,
            'confidence': confidence,
            'probabilities': probabilities
        }
    
    def predict_batch(self, image_paths):
        """
        Predict classes for a batch of images.
        
        Args:
            image_paths: List of paths to image files
        
        Returns:
            List of prediction dictionaries
        """
        results = []
        for image_path in image_paths:
            try:
                result = self.predict_image(image_path)
                result['image_path'] = image_path
                results.append(result)
            except Exception as e:
                print(f"Error processing {image_path}: {e}")
                results.append({
                    'image_path': image_path,
                    'error': str(e)
                })
        return results


def main():
    parser = argparse.ArgumentParser(description='Chest X-Ray Classification Inference')
    parser.add_argument('--model_path', type=str, default='models/best_model.pth',
                       help='Path to model checkpoint')
    parser.add_argument('--image', type=str, help='Path to single image file')
    parser.add_argument('--image_dir', type=str, help='Directory containing images')
    parser.add_argument('--output', type=str, help='Output file to save results (CSV)')
    
    args = parser.parse_args()
    
    # Initialize inference
    inference = ChestXRayInference(args.model_path)
    
    # Process single image
    if args.image:
        print(f"\nProcessing image: {args.image}")
        result = inference.predict_image(args.image)
        print(f"\nPrediction: {result['prediction']}")
        print(f"Confidence: {result['confidence']:.4f}")
        print(f"Probabilities:")
        for class_name, prob in result['probabilities'].items():
            print(f"  {class_name}: {prob:.4f}")
    
    # Process directory
    elif args.image_dir:
        print(f"\nProcessing images in directory: {args.image_dir}")
        image_paths = []
        for ext in ['*.jpg', '*.jpeg', '*.png', '*.jfif', '*.webp']:
            import glob
            image_paths.extend(glob.glob(os.path.join(args.image_dir, ext)))
            image_paths.extend(glob.glob(os.path.join(args.image_dir, ext.upper())))
        
        if not image_paths:
            print(f"No images found in {args.image_dir}")
            return
        
        print(f"Found {len(image_paths)} images")
        results = inference.predict_batch(image_paths)
        
        # Print results
        print("\nResults:")
        print("-" * 80)
        for result in results:
            if 'error' in result:
                print(f"{result['image_path']}: ERROR - {result['error']}")
            else:
                print(f"{result['image_path']}: {result['prediction']} "
                      f"(confidence: {result['confidence']:.4f})")
        
        # Save to file if requested
        if args.output:
            import pandas as pd
            df = pd.DataFrame(results)
            df.to_csv(args.output, index=False)
            print(f"\nResults saved to {args.output}")
    
    else:
        parser.print_help()
        print("\nError: Please provide either --image or --image_dir")


if __name__ == "__main__":
    main()

