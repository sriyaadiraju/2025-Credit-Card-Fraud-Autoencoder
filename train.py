# autoencoder for credit card fraud detection
# train only on normal transactions -> fraud = high reconstruction error
# usage: python train.py
import json

import numpy as np
import torch
import torch.nn as nn
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import train_test_split
from sklearn.ensemble import IsolationForest
from sklearn.metrics import (roc_auc_score, average_precision_score, precision_recall_curve,
                             confusion_matrix, classification_report, precision_score, recall_score, f1_score)

torch.manual_seed(42)
np.random.seed(42)

d = np.load("data/13_fraud.npz")
X, y = d["X"].astype(np.float32), d["y"].astype(int)
print(f"{len(X)} transactions, {y.sum()} fraud ({y.mean():.3%})")

# 60 / 20 / 20 split, stratified so each part has fraud
X_train, X_tmp, y_train, y_tmp = train_test_split(X, y, test_size=0.4, stratify=y, random_state=42)
X_val, X_test, y_val, y_test = train_test_split(X_tmp, y_tmp, test_size=0.5, stratify=y_tmp, random_state=42)

# autoencoder only sees normal transactions
X_train_normal = X_train[y_train == 0]
print(f"train on {len(X_train_normal)} normal, val {len(X_val)} ({y_val.sum()} fraud), test {len(X_test)} ({y_test.sum()} fraud)")


class AutoEncoder(nn.Module):
    def __init__(self, n_in):
        super().__init__()
        self.encoder = nn.Sequential(
            nn.Linear(n_in, 16), nn.ReLU(),
            nn.Linear(16, 8), nn.ReLU(),
            nn.Linear(8, 4),            # bottleneck
        )
        self.decoder = nn.Sequential(
            nn.Linear(4, 8), nn.ReLU(),
            nn.Linear(8, 16), nn.ReLU(),
            nn.Linear(16, n_in),
        )

    def forward(self, x):
        return self.decoder(self.encoder(x))


def recon_error(model, x):
    model.eval()
    with torch.no_grad():
        x = torch.from_numpy(x)
        return ((model(x) - x) ** 2).mean(dim=1).numpy()


model = AutoEncoder(X.shape[1])
opt = torch.optim.Adam(model.parameters(), lr=1e-3)
loss_fn = nn.MSELoss()
loader = torch.utils.data.DataLoader(torch.from_numpy(X_train_normal), batch_size=256, shuffle=True)
val_normal = X_val[y_val == 0]

EPOCHS = 30
history = {"train": [], "val": []}
for epoch in range(EPOCHS):
    model.train()
    total = 0
    for xb in loader:
        opt.zero_grad()
        loss = loss_fn(model(xb), xb)
        loss.backward()
        opt.step()
        total += loss.item() * len(xb)
    history["train"].append(total / len(X_train_normal))
    history["val"].append(float(recon_error(model, val_normal).mean()))
    if (epoch + 1) % 5 == 0:
        print(f"epoch {epoch + 1}: train loss {history['train'][-1]:.6f}, val loss (normal) {history['val'][-1]:.6f}")

torch.save(model.state_dict(), "autoencoder.pt")

# anomaly score = reconstruction error
val_err = recon_error(model, X_val)
test_err = recon_error(model, X_test)

# pick the threshold on validation: best F1
prec, rec, thr = precision_recall_curve(y_val, val_err)
f1s = 2 * prec[:-1] * rec[:-1] / (prec[:-1] + rec[:-1] + 1e-12)
threshold = float(thr[f1s.argmax()])
print(f"threshold (best F1 on val): {threshold:.6f}")

pred = (test_err > threshold).astype(int)

# baseline: Isolation Forest, also unsupervised
iso = IsolationForest(n_estimators=200, contamination="auto", random_state=42).fit(X_train_normal)
iso_val, iso_test = -iso.score_samples(X_val), -iso.score_samples(X_test)
p2, r2, t2 = precision_recall_curve(y_val, iso_val)
f2 = 2 * p2[:-1] * r2[:-1] / (p2[:-1] + r2[:-1] + 1e-12)
iso_pred = (iso_test > t2[f2.argmax()]).astype(int)


def scores(y_true, score, y_pred):
    return {"roc_auc": round(roc_auc_score(y_true, score), 4),
            "pr_auc": round(average_precision_score(y_true, score), 4),
            "precision": round(precision_score(y_true, y_pred), 4),
            "recall": round(recall_score(y_true, y_pred), 4),
            "f1": round(f1_score(y_true, y_pred), 4)}


results = {"Autoencoder": scores(y_test, test_err, pred),
           "Isolation Forest": scores(y_test, iso_test, iso_pred),
           "Random guess (PR-AUC = fraud rate)": {"pr_auc": round(float(y_test.mean()), 4)}}
for k, v in results.items():
    print(k, v)
with open("results.json", "w") as f:
    json.dump(results, f, indent=2)

report = classification_report(y_test, pred, target_names=["Normal", "Fraud"], digits=3)
print(report)
with open("classification_report.txt", "w") as f:
    f.write(report)

# plots
plt.figure(figsize=(6, 4))
plt.plot(range(1, EPOCHS + 1), history["train"], label="train (normal)")
plt.plot(range(1, EPOCHS + 1), history["val"], label="val (normal)")
plt.xlabel("epoch")
plt.ylabel("MSE")
plt.title("Autoencoder training loss")
plt.legend()
plt.tight_layout()
plt.savefig("training_loss.png", dpi=120)

plt.figure(figsize=(7, 4))
bins = np.logspace(np.log10(test_err.min()), np.log10(test_err.max()), 80)
plt.hist(test_err[y_test == 0], bins=bins, alpha=0.6, density=True, label="normal")
plt.hist(test_err[y_test == 1], bins=bins, alpha=0.6, density=True, label="fraud")
plt.axvline(threshold, color="red", linestyle="--", label="threshold")
plt.xscale("log")
plt.xlabel("reconstruction error (log scale)")
plt.ylabel("density")
plt.title("Reconstruction error - test set")
plt.legend()
plt.tight_layout()
plt.savefig("reconstruction_error.png", dpi=120)

plt.figure(figsize=(6, 5))
for name, s in [("Autoencoder", test_err), ("Isolation Forest", iso_test)]:
    p, r, _ = precision_recall_curve(y_test, s)
    plt.plot(r, p, label=f"{name} (PR-AUC {average_precision_score(y_test, s):.2f})")
plt.axhline(y_test.mean(), color="gray", linestyle=":", label="random")
plt.xlabel("recall")
plt.ylabel("precision")
plt.title("Precision-recall curve - test set")
plt.legend()
plt.tight_layout()
plt.savefig("pr_curve.png", dpi=120)

cm = confusion_matrix(y_test, pred)
plt.figure(figsize=(5, 4))
sns.heatmap(cm, annot=True, fmt="d", cmap="Blues", cbar=False,
            xticklabels=["Normal", "Fraud"], yticklabels=["Normal", "Fraud"])
plt.xlabel("Predicted")
plt.ylabel("Actual")
plt.title("Autoencoder - test set")
plt.tight_layout()
plt.savefig("confusion_matrix.png", dpi=120)
