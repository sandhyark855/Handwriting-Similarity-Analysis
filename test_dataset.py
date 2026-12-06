
from dataset_loader import HandwritingDataset

# Load training pairs
dataset = HandwritingDataset(
    "dataset/processed/iam_pairs.csv"
)

print("Total pairs:", len(dataset))

# Load one sample
image1, image2, label = dataset[0]

print("Image 1 shape:", image1.shape)
print("Image 2 shape:", image2.shape)
print("Label:", label.item())
print("Image 1 minimum:", image1.min().item())
print("Image 1 maximum:", image1.max().item())

print("\nImage preprocessing test successful!")
