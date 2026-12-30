# 2025 Credit Card Fraud Detection with an Autoencoder

An autoencoder (PyTorch) learns what **normal** card transactions look like. Fraud doesn't fit that pattern, so the model reconstructs it badly, and a high reconstruction error flags the transaction. No fraud labels are used for training, which matters in practice because fraud labels are rare and come late.

## Data
[Credit Card Fraud Detection](https://www.kaggle.com/datasets/mlg-ulb/creditcardfraud) (ULB Machine Learning Group): European card transactions from September 2013.
- **284,807 transactions, 492 fraud (0.17%)**, very imbalanced
- 29 numeric features (anonymized PCA components from the bank, plus the amount), scaled 0-1
- Preprocessed copy from the [ADBench](https://github.com/Minqi824/ADBench) anomaly detection benchmark, included as `data/13_fraud.npz` (46 MB). `download_data.py` downloads it again if needed
- Dataset license: Open Database License (DbCL)

## Approach
```
29 features -> 16 -> 8 -> 4 (bottleneck) -> 8 -> 16 -> 29
```
- Split 60 / 20 / 20 (train / val / test), stratified so each part has fraud
- **Autoencoder trained only on the 170,589 normal transactions** in train, MSE loss, Adam, 30 epochs
- Anomaly score = reconstruction error (MSE between input and output)
- Threshold picked on the **validation** set (best F1), then applied once to the test set
- Baseline: **Isolation Forest**, also unsupervised, trained on the same normal data

## Results (test set: 56,962 transactions, 99 fraud)
Accuracy is useless here (predicting "normal" for everything gives 99.8%), so the main metric is **PR-AUC** (precision-recall area).

| Model | ROC-AUC | PR-AUC | Precision | Recall | F1 |
|---|---|---|---|---|---|
| Random guess | 0.50 | 0.002 | | | |
| Isolation Forest | 0.953 | 0.133 | 19.5% | 25.3% | 22.0% |
| **Autoencoder** | **0.952** | **0.456** | **45.9%** | **45.5%** | **45.7%** |

![confusion matrix](confusion_matrix.png)

- Both models rank fraud well overall (ROC-AUC ~0.95), but the autoencoder's PR-AUC is **3.4x** Isolation Forest's, so its top alerts are much cleaner
- At the chosen threshold: catches **45 of 99 frauds** with **53 false alarms** out of 56,863 normal transactions (0.09% of normal traffic flagged)
- The threshold is a business choice: lower it to catch more fraud at the cost of more false alarms (see the PR curve)

![reconstruction error](reconstruction_error.png)

Normal transactions sit at low error, many frauds sit far to the right. The frauds mixed in with normal ones are the ones an unsupervised model can't separate.

![PR curve](pr_curve.png)

## How to run
```bash
pip install -r requirements.txt
python download_data.py   # optional, data/13_fraud.npz is already included
python train.py        # about 1 min on CPU
```

## Files
| File | What it does |
|---|---|
| `download_data.py` | Downloads the dataset |
| `train.py` | Autoencoder + Isolation Forest, threshold, evaluation, plots |
| `results.json`, `classification_report.txt` | Metrics |
| `confusion_matrix.png`, `reconstruction_error.png`, `pr_curve.png`, `training_loss.png` | Plots |
