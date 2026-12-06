
import torch
from torch.utils.data import DataLoader
from pathlib import Path

from model import SiameseNetwork
from dataset_loader import HandwritingDataset
from loss import ContrastiveLoss

# Configuration
BATCH_SIZE = 32
EPOCHS = 3
LEARNING_RATE = 0.001

DEVICE = torch.device(
    "cuda" if torch.cuda.is_available() else "cpu"
)

print("Training device:", DEVICE)

# Load datasets
train_dataset = HandwritingDataset(
    "dataset/processed/train_pairs.csv"
)

val_dataset = HandwritingDataset(
    "dataset/processed/val_pairs.csv"
)
train_dataset = torch.utils.data.Subset(train_dataset, range(2000))
val_dataset = torch.utils.data.Subset(val_dataset, range(500))

train_loader = DataLoader(
    train_dataset,
    batch_size=BATCH_SIZE,
    shuffle=True,
    num_workers=0
)

val_loader = DataLoader(
    val_dataset,
    batch_size=BATCH_SIZE,
    shuffle=False,
    num_workers=0
)

# Initialize model
model = SiameseNetwork().to(DEVICE)

criterion = ContrastiveLoss(margin=1.0)

optimizer = torch.optim.Adam(
    model.parameters(),
    lr=LEARNING_RATE
)

Path("models").mkdir(exist_ok=True)
Path("results").mkdir(exist_ok=True)

best_val_loss = float("inf")
history = []

# Training loop
for epoch in range(EPOCHS):

    model.train()
    train_loss = 0.0

    for img1, img2, label in train_loader:
        img1 = img1.to(DEVICE)
        img2 = img2.to(DEVICE)
        label = label.to(DEVICE)

        optimizer.zero_grad()

        _, _, distance = model(img1, img2)

        loss = criterion(distance, label)

        loss.backward()
        optimizer.step()

        train_loss += loss.item()

    train_loss /= len(train_loader)

    # Validation
    model.eval()
    val_loss = 0.0

    with torch.no_grad():
        for img1, img2, label in val_loader:
            img1 = img1.to(DEVICE)
            img2 = img2.to(DEVICE)
            label = label.to(DEVICE)

            _, _, distance = model(img1, img2)

            loss = criterion(distance, label)

            val_loss += loss.item()

    val_loss /= len(val_loader)

    history.append({
        "epoch": epoch + 1,
        "train_loss": train_loss,
        "val_loss": val_loss
    })

    print(
        f"Epoch [{epoch+1}/{EPOCHS}] "
        f"Train Loss: {train_loss:.4f} "
        f"Val Loss: {val_loss:.4f}"
    )

    if val_loss < best_val_loss:
        best_val_loss = val_loss

        torch.save(
            model.state_dict(),
            "models/best_model.pth"
        )

# Save training history
import pandas as pd

pd.DataFrame(history).to_csv(
    "results/training_history.csv",
    index=False
)

print("\nTraining completed!")
print("Best validation loss:", best_val_loss)
print("Model saved to models/best_model.pth")
