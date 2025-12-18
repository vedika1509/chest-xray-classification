"""
Evaluation script for Chest X-Ray classification model.
Generates comprehensive metrics and visualizations.
"""

import os
import argparse
import torch
import torch.nn as nn
from torch.utils.data import DataLoader
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import (
    accuracy_score, roc_auc_score, f1_score, precision_score, recall_score,
    confusion_matrix, classification_report, roc_curve, precision_recall_curve
)
import json

from data_preprocessing import load_metadata, create_data_splits, ChestXRayDataset
from data_augmentation import get_validation_augmentation
from model import create_model


def evaluate_model(model, dataloader, device):
    """Evaluate model on a dataset."""
    model.eval()
    all_preds = []
    all_labels = []
    all_probs = []
    
    with torch.no_grad():
        for images, labels in dataloader:
            images = images.to(device)
            labels = labels.to(device)
            
            outputs = model(images)
            probs = torch.softmax(outputs, dim=1)
            _, preds = torch.max(outputs, 1)
            
            all_preds.extend(preds.cpu().numpy())
            all_labels.extend(labels.cpu().numpy())
            all_probs.extend(probs[:, 1].cpu().numpy())  # Probability of Abnormal class
    
    return all_labels, all_preds, all_probs


def calculate_metrics(labels, preds, probs):
    """Calculate comprehensive metrics."""
    metrics = {
        'accuracy': accuracy_score(labels, preds),
        'precision': precision_score(labels, preds),
        'recall': recall_score(labels, preds),
        'f1_score': f1_score(labels, preds),
        'roc_auc': roc_auc_score(labels, probs) if len(set(labels)) > 1 else 0.0
    }
    return metrics


def plot_confusion_matrix(labels, preds, save_path):
    """Plot and save confusion matrix."""
    cm = confusion_matrix(labels, preds)
    
    plt.figure(figsize=(8, 6))
    sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', 
                xticklabels=['Normal', 'Abnormal'],
                yticklabels=['Normal', 'Abnormal'])
    plt.title('Confusion Matrix')
    plt.ylabel('True Label')
    plt.xlabel('Predicted Label')
    plt.tight_layout()
    plt.savefig(save_path, dpi=300, bbox_inches='tight')
    plt.close()
    print(f"Confusion matrix saved to {save_path}")


def plot_roc_curve(labels, probs, save_path):
    """Plot and save ROC curve."""
    fpr, tpr, thresholds = roc_curve(labels, probs)
    auc = roc_auc_score(labels, probs) if len(set(labels)) > 1 else 0.0
    
    plt.figure(figsize=(8, 6))
    plt.plot(fpr, tpr, label=f'ROC Curve (AUC = {auc:.4f})')
    plt.plot([0, 1], [0, 1], 'k--', label='Random Classifier')
    plt.xlabel('False Positive Rate')
    plt.ylabel('True Positive Rate')
    plt.title('ROC Curve')
    plt.legend()
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig(save_path, dpi=300, bbox_inches='tight')
    plt.close()
    print(f"ROC curve saved to {save_path}")


def plot_pr_curve(labels, probs, save_path):
    """Plot and save Precision-Recall curve."""
    precision, recall, thresholds = precision_recall_curve(labels, probs)
    pr_auc = np.trapz(precision, recall)
    
    plt.figure(figsize=(8, 6))
    plt.plot(recall, precision, label=f'PR Curve (AUC = {pr_auc:.4f})')
    plt.xlabel('Recall')
    plt.ylabel('Precision')
    plt.title('Precision-Recall Curve')
    plt.legend()
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig(save_path, dpi=300, bbox_inches='tight')
    plt.close()
    print(f"Precision-Recall curve saved to {save_path}")


def evaluate(
    model_path,
    test_df,
    device,
    batch_size=16,
    output_dir='evaluation_results'
):
    """Main evaluation function."""
    
    os.makedirs(output_dir, exist_ok=True)
    
    # Load model
    print("Loading model...")
    model = create_model(num_classes=2, dropout_rate=0.5, pretrained=False)
    checkpoint = torch.load(model_path, map_location=device)
    model.load_state_dict(checkpoint['model_state_dict'])
    model = model.to(device)
    model.eval()
    
    print(f"Model loaded from epoch {checkpoint.get('epoch', 'unknown')}")
    print(f"Validation AUC: {checkpoint.get('val_auc', 'unknown'):.4f}")
    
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
    
    # Evaluate
    print("\nEvaluating on test set...")
    labels, preds, probs = evaluate_model(model, test_loader, device)
    
    # Calculate metrics
    metrics = calculate_metrics(labels, preds, probs)
    
    print("\n" + "="*50)
    print("Test Set Metrics")
    print("="*50)
    for metric_name, metric_value in metrics.items():
        print(f"{metric_name.capitalize()}: {metric_value:.4f}")
    
    # Classification report
    print("\n" + "="*50)
    print("Classification Report")
    print("="*50)
    report = classification_report(labels, preds, 
                                   target_names=['Normal', 'Abnormal'],
                                   output_dict=True)
    print(classification_report(labels, preds, 
                                target_names=['Normal', 'Abnormal']))
    
    # Save metrics
    metrics['classification_report'] = report
    with open(os.path.join(output_dir, 'metrics.json'), 'w') as f:
        json.dump(metrics, f, indent=2)
    
    # Generate visualizations
    print("\nGenerating visualizations...")
    plot_confusion_matrix(labels, preds, 
                         os.path.join(output_dir, 'confusion_matrix.png'))
    plot_roc_curve(labels, probs, 
                   os.path.join(output_dir, 'roc_curve.png'))
    plot_pr_curve(labels, probs, 
                  os.path.join(output_dir, 'pr_curve.png'))
    
    # Save predictions
    results_df = pd.DataFrame({
        'true_label': labels,
        'predicted_label': preds,
        'probability_abnormal': probs
    })
    results_df.to_csv(os.path.join(output_dir, 'predictions.csv'), index=False)
    
    print(f"\nEvaluation results saved to {output_dir}/")
    
    return metrics


def main():
    parser = argparse.ArgumentParser(description='Evaluate Chest X-Ray Classification Model')
    parser.add_argument('--model_path', type=str, default='models/best_model.pth',
                       help='Path to model checkpoint')
    parser.add_argument('--batch_size', type=int, default=16, help='Batch size')
    parser.add_argument('--output_dir', type=str, default='evaluation_results',
                       help='Directory to save evaluation results')
    parser.add_argument('--random_seed', type=int, default=42, help='Random seed')
    
    args = parser.parse_args()
    
    # Device
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"Using device: {device}")
    
    # Load data
    print("Loading data...")
    df = load_metadata()
    _, _, test_df = create_data_splits(df, random_state=args.random_seed)
    
    # Evaluate
    metrics = evaluate(
        model_path=args.model_path,
        test_df=test_df,
        device=device,
        batch_size=args.batch_size,
        output_dir=args.output_dir
    )


if __name__ == "__main__":
    main()

