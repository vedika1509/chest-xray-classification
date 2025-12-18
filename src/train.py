"""
Training script for Chest X-Ray classification model.
"""

import argparse
import json
import os

import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from sklearn.metrics import accuracy_score, f1_score, precision_score, recall_score, roc_auc_score
from torch.optim.lr_scheduler import ReduceLROnPlateau
from torch.utils.data import DataLoader, WeightedRandomSampler
from tqdm import tqdm

from data_augmentation import get_training_augmentation, get_validation_augmentation
from data_preprocessing import ChestXRayDataset, create_data_splits, load_metadata
from focal_loss import FocalLoss, LabelSmoothingCrossEntropy
from model import create_model


def calculate_class_weights(df):
    """Calculate class weights for imbalanced dataset."""
    class_counts = df["label"].value_counts().sort_index()
    total = len(df)
    num_classes = len(class_counts)

    weights = []
    for i in range(num_classes):
        weight = total / (num_classes * class_counts[i])
        weights.append(weight)

    return torch.FloatTensor(weights)


def train_epoch(model, dataloader, criterion, optimizer, device):
    """Train for one epoch."""
    model.train()
    running_loss = 0.0
    all_preds = []
    all_labels = []

    for images, labels in tqdm(dataloader, desc="Training"):
        images = images.to(device)
        labels = labels.to(device)

        # Forward pass
        optimizer.zero_grad()
        outputs = model(images)
        loss = criterion(outputs, labels)

        # Backward pass
        loss.backward()
        optimizer.step()

        # Statistics
        running_loss += loss.item()
        _, preds = torch.max(outputs, 1)
        all_preds.extend(preds.cpu().numpy())
        all_labels.extend(labels.cpu().numpy())

    epoch_loss = running_loss / len(dataloader)
    epoch_acc = accuracy_score(all_labels, all_preds)

    return epoch_loss, epoch_acc


def validate_epoch(model, dataloader, criterion, device):
    """Validate for one epoch."""
    model.eval()
    running_loss = 0.0
    all_preds = []
    all_labels = []
    all_probs = []

    with torch.no_grad():
        for images, labels in tqdm(dataloader, desc="Validating"):
            images = images.to(device)
            labels = labels.to(device)

            outputs = model(images)
            loss = criterion(outputs, labels)

            running_loss += loss.item()
            probs = torch.softmax(outputs, dim=1)
            _, preds = torch.max(outputs, 1)

            all_preds.extend(preds.cpu().numpy())
            all_labels.extend(labels.cpu().numpy())
            all_probs.extend(probs[:, 1].cpu().numpy())  # Probability of Abnormal class

    epoch_loss = running_loss / len(dataloader)
    epoch_acc = accuracy_score(all_labels, all_preds)

    # Calculate additional metrics
    try:
        auc = roc_auc_score(all_labels, all_probs)
    except:
        auc = 0.0

    f1 = f1_score(all_labels, all_preds)
    precision = precision_score(all_labels, all_preds)
    recall = recall_score(all_labels, all_preds)

    return epoch_loss, epoch_acc, auc, f1, precision, recall


def train_model(
    train_df,
    val_df,
    model,
    device,
    batch_size=16,
    num_epochs=30,
    learning_rate=1e-4,
    weight_decay=1e-3,
    patience=5,
    model_save_dir="models",
    use_focal_loss=True,
    focal_alpha=0.25,
    focal_gamma=2.0,
    use_label_smoothing=False,
    label_smoothing=0.1,
    use_class_balanced_sampling=True,
    warmup_epochs=3,
):
    """Main training function."""

    # Create data loaders
    train_transform = get_training_augmentation()
    val_transform = get_validation_augmentation()

    train_dataset = ChestXRayDataset(
        train_df["image_path"].tolist(), train_df["label"].tolist(), transform=train_transform
    )
    val_dataset = ChestXRayDataset(
        val_df["image_path"].tolist(), val_df["label"].tolist(), transform=val_transform
    )

    # Create class-balanced sampler if requested
    if use_class_balanced_sampling:
        # Calculate sample weights for balanced sampling
        class_counts = train_df["label"].value_counts().sort_index()
        class_weights_list = []
        for label in train_df["label"]:
            class_weights_list.append(1.0 / class_counts[label])

        sampler = WeightedRandomSampler(
            weights=class_weights_list, num_samples=len(class_weights_list), replacement=True
        )
        train_loader = DataLoader(
            train_dataset, batch_size=batch_size, sampler=sampler, num_workers=2, pin_memory=True
        )
        print("Using class-balanced sampling")
    else:
        train_loader = DataLoader(
            train_dataset, batch_size=batch_size, shuffle=True, num_workers=2, pin_memory=True
        )
    val_loader = DataLoader(
        val_dataset, batch_size=batch_size, shuffle=False, num_workers=2, pin_memory=True
    )

    # Loss function - Use Focal Loss or Label Smoothing CrossEntropy
    if use_focal_loss:
        criterion = FocalLoss(alpha=focal_alpha, gamma=focal_gamma, reduction="mean")
        print(f"Using Focal Loss (alpha={focal_alpha}, gamma={focal_gamma})")
    elif use_label_smoothing:
        criterion = LabelSmoothingCrossEntropy(smoothing=label_smoothing, reduction="mean")
        print(f"Using Label Smoothing CrossEntropy (smoothing={label_smoothing})")
    else:
        # Fallback to weighted CrossEntropyLoss
        class_weights = calculate_class_weights(train_df)
        class_weights = class_weights.to(device)
        criterion = nn.CrossEntropyLoss(weight=class_weights)
        print(f"Using Weighted CrossEntropyLoss (weights: {class_weights.cpu().numpy()})")

    # Optimizer
    optimizer = optim.AdamW(model.parameters(), lr=learning_rate, weight_decay=weight_decay)

    # Learning rate scheduler with warmup
    # Main scheduler (ReduceLROnPlateau)
    scheduler = ReduceLROnPlateau(optimizer, mode="max", factor=0.5, patience=3)

    # Store initial learning rate for warmup
    initial_lr = learning_rate
    warmup_lr_step = initial_lr / warmup_epochs

    print(f"Using learning rate warmup for {warmup_epochs} epochs")

    # Training history
    history = {
        "train_loss": [],
        "train_acc": [],
        "val_loss": [],
        "val_acc": [],
        "val_auc": [],
        "val_f1": [],
        "val_precision": [],
        "val_recall": [],
    }

    best_val_acc = 0.0
    best_val_auc = 0.0
    patience_counter = 0

    os.makedirs(model_save_dir, exist_ok=True)

    print(f"\nStarting training for {num_epochs} epochs...")
    print(f"Device: {device}")
    print(f"Batch size: {batch_size}")
    print(f"Learning rate: {learning_rate}")
    print(f"Weight decay: {weight_decay}")

    for epoch in range(num_epochs):
        print(f"\nEpoch {epoch + 1}/{num_epochs}")
        print("-" * 50)

        # Train
        train_loss, train_acc = train_epoch(model, train_loader, criterion, optimizer, device)

        # Validate
        val_loss, val_acc, val_auc, val_f1, val_precision, val_recall = validate_epoch(
            model, val_loader, criterion, device
        )

        # Update learning rate with warmup
        if epoch < warmup_epochs:
            # Linear warmup
            warmup_lr = (epoch + 1) * warmup_lr_step
            for param_group in optimizer.param_groups:
                param_group["lr"] = warmup_lr
            current_lr = warmup_lr
        else:
            # Use ReduceLROnPlateau after warmup
            scheduler.step(val_auc)
            current_lr = optimizer.param_groups[0]["lr"]

        print(f"Learning rate: {current_lr:.6f}")

        # Save history
        history["train_loss"].append(train_loss)
        history["train_acc"].append(train_acc)
        history["val_loss"].append(val_loss)
        history["val_acc"].append(val_acc)
        history["val_auc"].append(val_auc)
        history["val_f1"].append(val_f1)
        history["val_precision"].append(val_precision)
        history["val_recall"].append(val_recall)

        print(f"Train Loss: {train_loss:.4f}, Train Acc: {train_acc:.4f}")
        print(f"Val Loss: {val_loss:.4f}, Val Acc: {val_acc:.4f}, Val AUC: {val_auc:.4f}")
        print(f"Val F1: {val_f1:.4f}, Precision: {val_precision:.4f}, Recall: {val_recall:.4f}")

        # Save best model
        if val_auc > best_val_auc:
            best_val_auc = val_auc
            best_val_acc = val_acc
            torch.save(
                {
                    "epoch": epoch + 1,
                    "model_state_dict": model.state_dict(),
                    "optimizer_state_dict": optimizer.state_dict(),
                    "val_acc": val_acc,
                    "val_auc": val_auc,
                    "history": history,
                },
                os.path.join(model_save_dir, "best_model.pth"),
            )
            print(f"Saved best model (AUC: {val_auc:.4f})")
            patience_counter = 0
        else:
            patience_counter += 1

        # Early stopping
        if patience_counter >= patience:
            print(f"\nEarly stopping triggered after {epoch + 1} epochs")
            break

    # Save final model
    torch.save(
        {
            "epoch": num_epochs,
            "model_state_dict": model.state_dict(),
            "optimizer_state_dict": optimizer.state_dict(),
            "val_acc": val_acc,
            "val_auc": val_auc,
            "history": history,
        },
        os.path.join(model_save_dir, "final_model.pth"),
    )

    # Save training history
    with open(os.path.join(model_save_dir, "training_history.json"), "w") as f:
        json.dump(history, f, indent=2)

    print("\nTraining completed!")
    print(f"Best validation accuracy: {best_val_acc:.4f}")
    print(f"Best validation AUC: {best_val_auc:.4f}")

    return history


def main():
    parser = argparse.ArgumentParser(description="Train Chest X-Ray Classification Model")
    parser.add_argument("--batch_size", type=int, default=16, help="Batch size")
    parser.add_argument("--epochs", type=int, default=30, help="Number of epochs")
    parser.add_argument("--lr", type=float, default=1e-4, help="Learning rate")
    parser.add_argument("--weight_decay", type=float, default=1e-3, help="Weight decay")
    parser.add_argument(
        "--use_focal_loss", action="store_true", default=True, help="Use Focal Loss"
    )
    parser.add_argument(
        "--focal_alpha", type=float, default=0.25, help="Focal Loss alpha parameter"
    )
    parser.add_argument("--focal_gamma", type=float, default=2.0, help="Focal Loss gamma parameter")
    parser.add_argument("--use_label_smoothing", action="store_true", help="Use label smoothing")
    parser.add_argument("--label_smoothing", type=float, default=0.1, help="Label smoothing factor")
    parser.add_argument(
        "--use_class_balanced_sampling",
        action="store_true",
        default=True,
        help="Use class-balanced sampling",
    )
    parser.add_argument("--warmup_epochs", type=int, default=3, help="Number of warmup epochs")
    parser.add_argument("--patience", type=int, default=5, help="Early stopping patience")
    parser.add_argument("--model_dir", type=str, default="models", help="Directory to save models")
    parser.add_argument("--random_seed", type=int, default=42, help="Random seed")

    args = parser.parse_args()

    # Set random seed
    torch.manual_seed(args.random_seed)
    np.random.seed(args.random_seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed(args.random_seed)
        torch.cuda.manual_seed_all(args.random_seed)

    # Device
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}")

    # Load and preprocess data
    print("Loading data...")
    df = load_metadata()
    train_df, val_df, test_df = create_data_splits(df, random_state=args.random_seed)

    # Create model with increased dropout
    print("Creating model...")
    model = create_model(num_classes=2, dropout_rate=0.7, pretrained=True)
    model = model.to(device)

    # Train
    history = train_model(
        train_df=train_df,
        val_df=val_df,
        model=model,
        device=device,
        batch_size=args.batch_size,
        num_epochs=args.epochs,
        learning_rate=args.lr,
        weight_decay=args.weight_decay,
        patience=args.patience,
        model_save_dir=args.model_dir,
        use_focal_loss=args.use_focal_loss,
        focal_alpha=args.focal_alpha,
        focal_gamma=args.focal_gamma,
        use_label_smoothing=args.use_label_smoothing,
        label_smoothing=args.label_smoothing,
        use_class_balanced_sampling=args.use_class_balanced_sampling,
        warmup_epochs=args.warmup_epochs,
    )


if __name__ == "__main__":
    main()
