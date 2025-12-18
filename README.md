# Chest X-Ray Classification Model

A deep learning model for binary classification of chest X-ray images into Normal vs. Abnormal categories. This project uses EfficientNet-B3 as the base architecture, fine-tuned on the COVID-19 Chest X-Ray Image Repository dataset.

## Overview

This project implements a complete machine learning pipeline for medical image classification, including:
- Data preprocessing and augmentation
- Model training with fine-tuning
- Model evaluation and metrics
- Inference capabilities
- Model explainability (Grad-CAM visualizations)

## Project Structure

```
AIIMS DELHI/
├── src/
│   ├── __init__.py
│   ├── data_preprocessing.py      # Data loading and preprocessing
│   ├── data_augmentation.py       # Augmentation strategies
│   ├── model.py                   # EfficientNet-B3 model architecture
│   ├── train.py                   # Training script
│   ├── evaluate.py                # Evaluation script
│   ├── inference.py               # Inference script
│   ├── explainability.py          # Explainability methods (Grad-CAM)
│   └── generate_visualizations.py # Visualization generation
├── notebooks/
│   └── training_pipeline.ipynb    # Interactive training notebook
├── models/                         # Saved model weights
├── visualizations/                # Generated visualizations
├── data/                           # Data splits and processed data
├── covid19/                        # Original image dataset
├── metadata.csv                    # Dataset metadata
├── requirements.txt               # Python dependencies
├── README.md                       # This file
└── report.md                       # Project report
```

## Installation

1. **Clone or navigate to the project directory:**
   ```bash
   cd "AIIMS DELHI"
   ```

2. **Install dependencies:**
   ```bash
   pip install -r requirements.txt
   ```

3. **Verify installation:**
   ```bash
   python -c "import torch; print(f'PyTorch version: {torch.__version__}')"
   ```

## Dataset

The project uses the COVID-19 Chest X-Ray Image Repository dataset:
- **Source**: [Figshare](https://figshare.com/articles/dataset/COVID-19_Chest_X-Ray_Image_Repository/12580328)
- **Total samples**: 452 images
- **Labels**: Binary classification based on `pcr_test` column
  - `positive` → Abnormal (1)
  - `negative` → Normal (0)
- **Class distribution**: 359 Abnormal, 23 Normal (after filtering)

## Usage

### 1. Data Preprocessing

The data preprocessing is handled automatically, but you can test it:

```bash
python src/data_preprocessing.py
```

This will:
- Load metadata from `metadata.csv`
- Filter valid samples
- Create stratified train/validation/test splits (70/15/15)
- Save split information to `data/` directory

### 2. Training

Train the model:

```bash
python src/train.py --batch_size 16 --epochs 30 --lr 1e-4
```

**Hyperparameters:**
- Batch size: 16 (default, adjust based on GPU memory)
- Epochs: 30 (with early stopping)
- Learning rate: 1e-4
- Weight decay: 1e-4
- Optimizer: AdamW
- Loss: CrossEntropyLoss with class weights

**Training outputs:**
- Best model: `models/best_model.pth`
- Final model: `models/final_model.pth`
- Training history: `models/training_history.json`

### 3. Evaluation

Evaluate the trained model:

```bash
python src/evaluate.py --model_path models/best_model.pth
```

This generates:
- Confusion matrix (`evaluation_results/confusion_matrix.png`)
- ROC curve (`evaluation_results/roc_curve.png`)
- Precision-Recall curve (`evaluation_results/pr_curve.png`)
- Classification metrics (`evaluation_results/metrics.json`)
- Predictions (`evaluation_results/predictions.csv`)

### 4. Inference

Run inference on new images:

**Single image:**
```bash
python src/inference.py --model_path models/best_model.pth --image path/to/image.jpg
```

**Directory of images:**
```bash
python src/inference.py --model_path models/best_model.pth --image_dir path/to/images/ --output results.csv
```

### 5. Explainability Visualizations

Generate Grad-CAM visualizations:

```bash
python src/generate_visualizations.py --model_path models/best_model.pth --num_examples 5
```

This creates visualizations showing:
- Correct predictions (Normal and Abnormal)
- Incorrect predictions (False Positives and False Negatives)
- Low confidence predictions

Visualizations are saved to `visualizations/` directory.

### 6. Interactive Notebook

For interactive exploration and training:

```bash
jupyter notebook notebooks/training_pipeline.ipynb
```

## Model Architecture

**Base Model**: EfficientNet-B3 (pretrained on ImageNet)

**Modifications**:
- Binary classification head (2 classes: Normal, Abnormal)
- Dropout (0.5) before final layer
- Partial fine-tuning (first 50% of layers frozen)

**Rationale**:
- EfficientNet provides excellent accuracy-to-efficiency tradeoff
- Proven performance on medical imaging tasks
- Better than ResNet for transfer learning on limited data

## Key Features

1. **Class Imbalance Handling**: Weighted loss function and stratified data splits
2. **Conservative Augmentation**: Medical image-appropriate augmentations (flip, rotation, brightness/contrast)
3. **Early Stopping**: Prevents overfitting with patience-based early stopping
4. **Comprehensive Metrics**: Accuracy, AUC-ROC, F1-score, Precision, Recall
5. **Model Explainability**: Grad-CAM visualizations for interpretability

## Results

After training, the model achieves:
- Metrics are saved in `evaluation_results/metrics.json`
- Visualizations show model attention regions
- See `report.md` for detailed results and analysis

## Requirements

- Python 3.8+
- PyTorch 2.0+
- CUDA-capable GPU (recommended) or CPU
- See `requirements.txt` for full dependency list

## File Descriptions

- `src/data_preprocessing.py`: Handles data loading, label mapping, and train/val/test splits
- `src/data_augmentation.py`: Defines augmentation transforms for training and validation
- `src/model.py`: EfficientNet-B3 model architecture with binary classifier
- `src/train.py`: Complete training pipeline with metrics tracking
- `src/evaluate.py`: Model evaluation with comprehensive metrics
- `src/inference.py`: Inference script for new images
- `src/explainability.py`: Grad-CAM and Integrated Gradients implementation
- `src/generate_visualizations.py`: Script to generate explainability visualizations

## Troubleshooting

**Out of Memory Error:**
- Reduce batch size: `--batch_size 8`
- Use smaller image size (modify in `data_augmentation.py`)

**Missing Images:**
- Ensure all images are in the `covid19/` directory
- Check that filenames in `metadata.csv` match actual image files

**CUDA Errors:**
- The code automatically falls back to CPU if CUDA is unavailable
- Ensure PyTorch is installed with CUDA support if using GPU

## License

This project is for educational/research purposes. Please refer to the original dataset license for image usage.

## Contact

For questions or issues, please refer to the project documentation or report.

