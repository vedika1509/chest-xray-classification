"""
Script to generate explainability visualizations for representative examples.
Creates 3-5 visualizations showing correct and incorrect predictions.
"""

import os
import argparse
import torch
import numpy as np
import pandas as pd
from PIL import Image
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches

from data_preprocessing import load_metadata, create_data_splits, ChestXRayDataset
from data_augmentation import get_validation_augmentation
from model import create_model
from explainability import ModelExplainer
from evaluate import evaluate_model
from torch.utils.data import DataLoader


def select_representative_examples(test_df, predictions_df, num_examples=5):
    """
    Select representative examples for visualization.
    
    Args:
        test_df: Test dataframe with true labels
        predictions_df: DataFrame with predictions
        num_examples: Number of examples to select
    
    Returns:
        List of example indices
    """
    # Merge dataframes
    merged = test_df.reset_index().merge(
        predictions_df.reset_index(),
        left_index=True,
        right_index=True,
        how='inner'
    )
    
    # Find correct and incorrect predictions
    merged['correct'] = merged['true_label'] == merged['predicted_label']
    
    # Select examples
    examples = []
    
    # 1. Correct Normal prediction (high confidence)
    correct_normal = merged[(merged['correct']) & (merged['true_label'] == 0)]
    if len(correct_normal) > 0:
        idx = correct_normal['probability_abnormal'].idxmin()  # Lowest abnormal prob
        examples.append(('Correct Normal (High Confidence)', idx))
    
    # 2. Correct Abnormal prediction (high confidence)
    correct_abnormal = merged[(merged['correct']) & (merged['true_label'] == 1)]
    if len(correct_abnormal) > 0:
        idx = correct_abnormal['probability_abnormal'].idxmax()  # Highest abnormal prob
        examples.append(('Correct Abnormal (High Confidence)', idx))
    
    # 3. False Positive (predicted Abnormal but actually Normal)
    false_positives = merged[(~merged['correct']) & (merged['predicted_label'] == 1)]
    if len(false_positives) > 0:
        idx = false_positives['probability_abnormal'].idxmax()
        examples.append(('False Positive', idx))
    
    # 4. False Negative (predicted Normal but actually Abnormal)
    false_negatives = merged[(~merged['correct']) & (merged['predicted_label'] == 0)]
    if len(false_negatives) > 0:
        idx = false_negatives['probability_abnormal'].idxmin()
        examples.append(('False Negative', idx))
    
    # 5. Low confidence prediction (if available)
    if len(examples) < num_examples:
        low_confidence = merged[merged['probability_abnormal'].between(0.4, 0.6)]
        if len(low_confidence) > 0:
            idx = low_confidence.iloc[0].name
            label = 'Low Confidence'
            if not low_confidence.iloc[0]['correct']:
                label += ' (Incorrect)'
            examples.append((label, idx))
    
    return examples, merged


def create_visualization(image_path, attribution, prediction, confidence, 
                        true_label, label_name, save_path):
    """
    Create a single visualization with attribution overlay.
    
    Args:
        image_path: Path to original image
        attribution: Attribution heatmap
        prediction: Model prediction (0 or 1)
        confidence: Prediction confidence
        true_label: True label (0 or 1)
        label_name: Name for this example
        save_path: Path to save visualization
    """
    # Load original image
    original_image = np.array(Image.open(image_path).convert('RGB'))
    
    # Resize attribution to match image
    from scipy.ndimage import zoom
    if attribution.shape != original_image.shape[:2]:
        zoom_factors = (
            original_image.shape[0] / attribution.shape[0],
            original_image.shape[1] / attribution.shape[1]
        )
        attribution = zoom(attribution, zoom_factors, order=1)
    
    # Create figure
    fig, axes = plt.subplots(1, 3, figsize=(18, 6))
    
    # Original image
    axes[0].imshow(original_image)
    axes[0].set_title('Original Image', fontsize=14, fontweight='bold')
    axes[0].axis('off')
    
    # Attribution heatmap
    im = axes[1].imshow(attribution, cmap='jet', alpha=0.9)
    axes[1].set_title('Grad-CAM Heatmap', fontsize=14, fontweight='bold')
    axes[1].axis('off')
    plt.colorbar(im, ax=axes[1], fraction=0.046, pad=0.04)
    
    # Overlay
    axes[2].imshow(original_image)
    overlay = axes[2].imshow(attribution, cmap='jet', alpha=0.5, interpolation='bilinear')
    axes[2].set_title('Overlay', fontsize=14, fontweight='bold')
    axes[2].axis('off')
    
    # Add text box with prediction info
    class_names = ['Normal', 'Abnormal']
    pred_name = class_names[prediction]
    true_name = class_names[true_label]
    
    is_correct = prediction == true_label
    status = "✓ CORRECT" if is_correct else "✗ INCORRECT"
    color = 'green' if is_correct else 'red'
    
    info_text = f"{label_name}\n\n"
    info_text += f"Prediction: {pred_name}\n"
    info_text += f"True Label: {true_name}\n"
    info_text += f"Confidence: {confidence:.3f}\n"
    info_text += f"Status: {status}"
    
    fig.text(0.5, 0.02, info_text, ha='center', fontsize=12,
             bbox=dict(boxstyle='round', facecolor='wheat', alpha=0.8))
    
    plt.tight_layout()
    plt.subplots_adjust(bottom=0.15)
    plt.savefig(save_path, dpi=300, bbox_inches='tight')
    plt.close()
    
    print(f"Saved visualization: {save_path}")


def generate_visualizations(
    model_path,
    test_df,
    device,
    output_dir='visualizations',
    num_examples=5,
    batch_size=16
):
    """
    Generate explainability visualizations for representative examples.
    
    Args:
        model_path: Path to trained model
        test_df: Test dataframe
        device: Device to run on
        output_dir: Directory to save visualizations
        num_examples: Number of examples to visualize
        batch_size: Batch size for evaluation
    """
    os.makedirs(output_dir, exist_ok=True)
    
    # Load model
    print("Loading model...")
    model = create_model(num_classes=2, dropout_rate=0.5, pretrained=False)
    checkpoint = torch.load(model_path, map_location=device)
    model.load_state_dict(checkpoint['model_state_dict'])
    model = model.to(device)
    model.eval()
    
    # Create test dataloader
    test_transform = get_validation_augmentation()
    test_dataset = ChestXRayDataset(
        test_df['image_path'].tolist(),
        test_df['label'].tolist(),
        transform=test_transform
    )
    test_loader = DataLoader(
        test_dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=2
    )
    
    # Evaluate to get predictions
    print("Evaluating model on test set...")
    labels, preds, probs = evaluate_model(model, test_loader, device)
    
    # Create predictions dataframe
    predictions_df = pd.DataFrame({
        'true_label': labels,
        'predicted_label': preds,
        'probability_abnormal': probs
    })
    
    # Select representative examples
    print("Selecting representative examples...")
    examples, merged = select_representative_examples(test_df, predictions_df, num_examples)
    
    # Create explainer
    explainer = ModelExplainer(model, device)
    
    # Generate visualizations
    print(f"\nGenerating {len(examples)} visualizations...")
    for i, (label_name, idx) in enumerate(examples):
        print(f"\nProcessing example {i+1}/{len(examples)}: {label_name}")
        
        # Get image info
        row = merged.loc[idx]
        image_path = row['image_path']
        true_label = int(row['true_label'])
        predicted_label = int(row['predicted_label'])
        confidence = float(row['probability_abnormal'])
        if predicted_label == 0:
            confidence = 1 - confidence  # Confidence for predicted class
        
        # Get attribution
        image_tensor, _ = explainer.preprocess_image(image_path)
        attribution = explainer.compute_gradcam(image_tensor, target_class=predicted_label)
        
        # Create visualization
        save_path = os.path.join(output_dir, f'example_{i+1}_{label_name.replace(" ", "_").replace("(", "").replace(")", "")}.png')
        create_visualization(
            image_path,
            attribution,
            predicted_label,
            confidence,
            true_label,
            label_name,
            save_path
        )
    
    # Create summary figure
    print("\nCreating summary figure...")
    create_summary_figure(examples, merged, explainer, output_dir)
    
    print(f"\nAll visualizations saved to {output_dir}/")


def create_summary_figure(examples, merged, explainer, output_dir):
    """Create a summary figure with all examples."""
    num_examples = len(examples)
    fig, axes = plt.subplots(num_examples, 3, figsize=(18, 6 * num_examples))
    
    if num_examples == 1:
        axes = axes.reshape(1, -1)
    
    for i, (label_name, idx) in enumerate(examples):
        row = merged.loc[idx]
        image_path = row['image_path']
        true_label = int(row['true_label'])
        predicted_label = int(row['predicted_label'])
        confidence = float(row['probability_abnormal'])
        if predicted_label == 0:
            confidence = 1 - confidence
        
        # Load image and compute attribution
        original_image = np.array(Image.open(image_path).convert('RGB'))
        image_tensor, _ = explainer.preprocess_image(image_path)
        attribution = explainer.compute_gradcam(image_tensor, target_class=predicted_label)
        
        # Resize attribution
        from scipy.ndimage import zoom
        if attribution.shape != original_image.shape[:2]:
            zoom_factors = (
                original_image.shape[0] / attribution.shape[0],
                original_image.shape[1] / attribution.shape[1]
            )
            attribution = zoom(attribution, zoom_factors, order=1)
        
        # Plot
        axes[i, 0].imshow(original_image)
        axes[i, 0].set_title('Original', fontsize=12)
        axes[i, 0].axis('off')
        
        axes[i, 1].imshow(attribution, cmap='jet')
        axes[i, 1].set_title('Grad-CAM', fontsize=12)
        axes[i, 1].axis('off')
        
        axes[i, 2].imshow(original_image)
        axes[i, 2].imshow(attribution, cmap='jet', alpha=0.5)
        axes[i, 2].set_title('Overlay', fontsize=12)
        axes[i, 2].axis('off')
        
        # Add label
        class_names = ['Normal', 'Abnormal']
        pred_name = class_names[predicted_label]
        true_name = class_names[true_label]
        status = "✓" if predicted_label == true_label else "✗"
        axes[i, 0].text(0.02, 0.98, f"{label_name}\n{status} Pred: {pred_name}, True: {true_name}\nConf: {confidence:.3f}",
                       transform=axes[i, 0].transAxes, fontsize=10,
                       verticalalignment='top', bbox=dict(boxstyle='round', facecolor='white', alpha=0.8))
    
    plt.suptitle('Model Explainability Visualizations', fontsize=16, fontweight='bold', y=0.995)
    plt.tight_layout()
    plt.savefig(os.path.join(output_dir, 'summary.png'), dpi=300, bbox_inches='tight')
    plt.close()
    print(f"Summary figure saved to {output_dir}/summary.png")


def main():
    parser = argparse.ArgumentParser(description='Generate Explainability Visualizations')
    parser.add_argument('--model_path', type=str, default='models/best_model.pth',
                       help='Path to model checkpoint')
    parser.add_argument('--num_examples', type=int, default=5,
                       help='Number of examples to visualize')
    parser.add_argument('--output_dir', type=str, default='visualizations',
                       help='Directory to save visualizations')
    parser.add_argument('--batch_size', type=int, default=16, help='Batch size')
    parser.add_argument('--random_seed', type=int, default=42, help='Random seed')
    
    args = parser.parse_args()
    
    # Device
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"Using device: {device}")
    
    # Load data
    print("Loading data...")
    df = load_metadata()
    _, _, test_df = create_data_splits(df, random_state=args.random_seed)
    
    # Generate visualizations
    generate_visualizations(
        model_path=args.model_path,
        test_df=test_df,
        device=device,
        output_dir=args.output_dir,
        num_examples=args.num_examples,
        batch_size=args.batch_size
    )


if __name__ == "__main__":
    main()

