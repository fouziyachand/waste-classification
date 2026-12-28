# Waste Classification Benchmark

This project benchmarks 15 combinations of pretrained CNN feature extractors and classical machine learning classifiers for binary waste classification (Organic vs. Recyclable).

Instead of training deep networks from scratch, images are passed through frozen pretrained backbones to extract feature vectors. Those vectors are then used to train and compare five classical classifiers.

## Dataset and Data Leak Audit

The project uses the Kaggle Waste Classification dataset (`techsash/waste-classification-data`), which originally contains 22,564 training images and 2,513 test images split into two classes: Organic (O) and Recyclable (R).

Before training, an MD5 hash audit (`src/audit_and_clean.py`) was run to check for overlap between the splits. It found 285 exact byte-identical duplicates from TRAIN inside TEST (roughly 11.3% of the test set). Those 285 test files were excluded in `features/clean_manifest.csv`, leaving 22,564 training images and 2,228 clean test images. All images were loaded with `.convert("RGB")` to handle palette mode PNG files saved with `.jpg` extensions.

## Model Combinations and Summary

### DenseNet121 (1024-dim features)
XGBoost: 92.32% accuracy, 91.79% F1-score, 26.56s training time.
Random Forest: 91.56% accuracy, 90.97% F1-score, 20.45s training time.
SVM: 89.45% accuracy, 88.45% F1-score, 3.68s training time.
Logistic Regression: 89.27% accuracy, 88.26% F1-score, 1.88s training time.
KNN: 88.64% accuracy, 87.41% F1-score, 0.26s training time.

DenseNet121 produced the best overall result in the project when paired with XGBoost. Tree ensembles worked much better on its 1024-dimensional embeddings than linear or distance-based classifiers.

### MobileNetV2 (1280-dim features)
XGBoost: 91.70% accuracy, 91.04% F1-score, 32.45s training time.
Random Forest: 91.38% accuracy, 90.73% F1-score, 20.37s training time.
KNN: 90.98% accuracy, 90.33% F1-score, 0.70s training time.
SVM: 90.13% accuracy, 89.27% F1-score, 10.52s training time.
Logistic Regression: 89.77% accuracy, 88.81% F1-score, 1.92s training time.

MobileNetV2 delivered the most consistent performance across every classifier type, scoring above 89.7% accuracy with all five models. It also produced the strongest KNN and SVM results despite being a lightweight backbone.

### ResNet18 (512-dim features)
XGBoost: 89.95% accuracy, 89.11% F1-score, 14.51s training time.
SVM: 88.91% accuracy, 88.07% F1-score, 1.57s training time.
Random Forest: 88.60% accuracy, 87.55% F1-score, 10.19s training time.
Logistic Regression: 88.29% accuracy, 87.27% F1-score, 0.66s training time.
KNN: 86.54% accuracy, 84.85% F1-score, 0.11s training time.

ResNet18 was the fastest to train and had the smallest feature size, but trailed both DenseNet121 and MobileNetV2 in accuracy across all classifiers.

## Overall Findings

Tree ensembles (XGBoost and Random Forest) took the top four spots overall, with DenseNet121 and XGBoost reaching the highest accuracy (92.32%) and F1-score (91.79%). Across all 15 combinations, precision on the Recyclable class stayed between 95.1% and 98.6% while recall ranged from 75.5% to 86.0%, showing that the models are more likely to misclassify a recyclable item as organic than the other way around.

## Visual Comparisons

### Accuracy Heatmap
![Accuracy Heatmap](results/accuracy_heatmap.png)

### F1-Score Comparison
![F1-Score Comparison](results/f1_comparison.png)

## How to Run

1. Install dependencies using `pip install -r requirements.txt`.
2. Download `techsash/waste-classification-data` from Kaggle and place the single `DATASET/` folder inside `data/`.
3. Run the scripts in order:
   ```bash
   python src/audit_and_clean.py
   python src/extract_features.py
   python src/train_benchmark.py
   python src/plot_results.py