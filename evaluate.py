
import torch
import numpy as np
import pandas as pd
import json

from torch.utils.data import DataLoader
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    confusion_matrix,
    classification_report
)

from model import SiameseNetwork
from dataset_loader import HandwritingDataset

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
BATCH_SIZE = 32

# Load trained model
model = SiameseNetwork().to(DEVICE)
model.load_state_dict(
    torch.load("models/best_model.pth", map_location=DEVICE)
)
model.eval()

print("Trained model loaded successfully!")
print("Evaluation device:", DEVICE)


def get_distances(csv_path):
    dataset = HandwritingDataset(csv_path)
    loader = DataLoader(
        dataset,
        batch_size=BATCH_SIZE,
        shuffle=False,
        num_workers=0
    )

    all_distances = []
    all_labels = []

    with torch.no_grad():
        for img1, img2, labels in loader:
            img1 = img1.to(DEVICE)
            img2 = img2.to(DEVICE)

            _, _, distances = model(img1, img2)

            all_distances.extend(distances.cpu().numpy())
            all_labels.extend(labels.numpy())

    return np.array(all_distances), np.array(all_labels).astype(int)


# Step 1: Select threshold using validation data
print("\nEvaluating validation dataset...")
val_distances, val_labels = get_distances(
    "dataset/processed/val_pairs.csv"
)

thresholds = np.linspace(
    val_distances.min(),
    val_distances.max(),
    200
)

best_threshold = 0
best_f1 = -1

for threshold in thresholds:
    predictions = (val_distances <= threshold).astype(int)
    score = f1_score(val_labels, predictions, zero_division=0)

    if score > best_f1:
        best_f1 = score
        best_threshold = float(threshold)

print("Selected validation threshold:", best_threshold)
print("Validation F1-score:", best_f1)


# Step 2: Evaluate test data ONCE
print("\nEvaluating test dataset...")
test_distances, test_labels = get_distances(
    "dataset/processed/test_pairs.csv"
)

test_predictions = (
    test_distances <= best_threshold
).astype(int)

accuracy = accuracy_score(test_labels, test_predictions)
precision = precision_score(
    test_labels, test_predictions, zero_division=0
)
recall = recall_score(
    test_labels, test_predictions, zero_division=0
)
f1 = f1_score(
    test_labels, test_predictions, zero_division=0
)

cm = confusion_matrix(test_labels, test_predictions)

print("\n========== FINAL TEST RESULTS ==========")
print(f"Accuracy:  {accuracy:.4f}")
print(f"Precision: {precision:.4f}")
print(f"Recall:    {recall:.4f}")
print(f"F1-score:  {f1:.4f}")

print("\nConfusion Matrix:")
print(cm)

print("\nClassification Report:")
print(classification_report(
    test_labels,
    test_predictions,
    target_names=["Different Writer", "Same Writer"],
    zero_division=0
))

# Save results
results = {
    "threshold": best_threshold,
    "validation_f1": float(best_f1),
    "test_accuracy": float(accuracy),
    "test_precision": float(precision),
    "test_recall": float(recall),
    "test_f1": float(f1),
    "confusion_matrix": cm.tolist()
}

with open("results/evaluation_results.json", "w") as file:
    json.dump(results, file, indent=4)

print("\nEvaluation completed!")
print("Results saved to results/evaluation_results.json")
