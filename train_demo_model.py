import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score, f1_score,
    roc_auc_score, confusion_matrix, ConfusionMatrixDisplay, RocCurveDisplay
)
from sklearn.model_selection import train_test_split
from torch import nn
from torch.utils.data import DataLoader

from src.data import make_synthetic_dataset, MultimodalDataset, CLINICAL_FEATURES
from src.model import AttentionFusionModel


ROOT = Path(__file__).resolve().parent
OUT = ROOT / "outputs"
OUT.mkdir(exist_ok=True)
MODEL_PATH = ROOT / "glioma_attention_demo.pt"

def main():
    torch.manual_seed(42)
    np.random.seed(42)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Device: {device}")
    print("Generating synthetic demonstration data (not patient data)...")

    images, clinical, labels = make_synthetic_dataset(n_samples=800)
    indices = np.arange(len(labels))
    train_idx, test_idx = train_test_split(
        indices, test_size=0.20, random_state=42, stratify=labels
    )

    # Fit clinical normalization on training data only.
    clinical_mean = clinical[train_idx].mean(axis=0)
    clinical_std = clinical[train_idx].std(axis=0)
    clinical_std[clinical_std == 0] = 1.0
    clinical_scaled = (clinical - clinical_mean) / clinical_std

    train_ds = MultimodalDataset(images[train_idx], clinical_scaled[train_idx], labels[train_idx])
    test_ds = MultimodalDataset(images[test_idx], clinical_scaled[test_idx], labels[test_idx])
    train_loader = DataLoader(train_ds, batch_size=32, shuffle=True)
    test_loader = DataLoader(test_ds, batch_size=64, shuffle=False)

    model = AttentionFusionModel(clinical_dim=len(CLINICAL_FEATURES)).to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=0.001)
    criterion = nn.BCEWithLogitsLoss()
    epochs = 10
    history = {"train_loss": []}

    for epoch in range(epochs):
        model.train()
        total_loss = 0.0
        for image_batch, clinical_batch, y_batch in train_loader:
            image_batch = image_batch.to(device)
            clinical_batch = clinical_batch.to(device)
            y_batch = y_batch.to(device)
            optimizer.zero_grad()
            logits, _ = model(image_batch, clinical_batch)
            loss = criterion(logits, y_batch)
            loss.backward()
            optimizer.step()
            total_loss += loss.item() * len(y_batch)

        epoch_loss = total_loss / len(train_ds)
        history["train_loss"].append(epoch_loss)
        print(f"Epoch {epoch+1:02d}/{epochs} - loss: {epoch_loss:.4f}")

    model.eval()
    y_true, y_prob, attention_values = [], [], []
    with torch.no_grad():
        for image_batch, clinical_batch, y_batch in test_loader:
            logits, weights = model(image_batch.to(device), clinical_batch.to(device))
            y_prob.extend(torch.sigmoid(logits).cpu().numpy().tolist())
            y_true.extend(y_batch.numpy().tolist())
            attention_values.extend(weights.cpu().numpy().tolist())

    y_true = np.asarray(y_true).astype(int)
    y_prob = np.asarray(y_prob)
    y_pred = (y_prob >= 0.5).astype(int)
    metrics = {
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "precision": float(precision_score(y_true, y_pred, zero_division=0)),
        "recall": float(recall_score(y_true, y_pred, zero_division=0)),
        "f1_score": float(f1_score(y_true, y_pred, zero_division=0)),
        "roc_auc": float(roc_auc_score(y_true, y_prob)),
        "test_samples": int(len(y_true)),
        "data_type": "synthetic demonstration data",
        "clinical_feature_order": CLINICAL_FEATURES,
    }

    with open(OUT / "demo_metrics.json", "w") as f:
        json.dump(metrics, f, indent=2)

    with open(OUT / "training_history.json", "w") as f:
        json.dump(history, f, indent=2)

    plt.figure()
    plt.plot(range(1, epochs+1), history["train_loss"], marker="o")
    plt.xlabel("Epoch")
    plt.ylabel("Training loss")
    plt.title("Training loss (synthetic demonstration data)")
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig(OUT / "training_loss.png", dpi=160)
    plt.close()

    fig, ax = plt.subplots()
    ConfusionMatrixDisplay(
        confusion_matrix(y_true, y_pred),
        display_labels=["LGG-like demo", "GBM-like demo"]
    ).plot(ax=ax, colorbar=False)
    ax.set_title("Confusion matrix (synthetic demonstration data)")
    fig.tight_layout()
    fig.savefig(OUT / "confusion_matrix.png", dpi=160)
    plt.close(fig)

    fig, ax = plt.subplots()
    RocCurveDisplay.from_predictions(y_true, y_prob, ax=ax)
    ax.set_title("ROC curve (synthetic demonstration data)")
    fig.tight_layout()
    fig.savefig(OUT / "roc_curve.png", dpi=160)
    plt.close(fig)

    torch.save({
        "model_state_dict": model.cpu().state_dict(),
        "clinical_mean": clinical_mean.tolist(),
        "clinical_std": clinical_std.tolist(),
        "clinical_feature_order": CLINICAL_FEATURES,
        "class_names": ["LGG-like demo class", "GBM-like demo class"],
        "image_size": 64,
        "data_notice": "Trained only on synthetic demonstration data. Not medically valid."
    }, MODEL_PATH)

    print("\nDemo training complete.")
    print(json.dumps(metrics, indent=2))
    print(f"\nSaved model: {MODEL_PATH}")
    print(f"Saved evaluation files: {OUT}")

if __name__ == "__main__":
    main()
