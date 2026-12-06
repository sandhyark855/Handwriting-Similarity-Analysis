
from pathlib import Path
import random
import pandas as pd

random.seed(42)

# Load prepared metadata
df = pd.read_csv("dataset/processed/iam_metadata.csv")

# Group images by writer
writer_groups = {
    writer: group["image_path"].tolist()
    for writer, group in df.groupby("writer_id")
}

writers = list(writer_groups.keys())

pairs = []
positive_count = 0
negative_count = 0

# Create positive and negative pairs
for _ in range(10000):

    # Positive pair: same writer
    writer = random.choice(writers)
    images = writer_groups[writer]

    if len(images) >= 2:
        image1, image2 = random.sample(images, 2)
        pairs.append([image1, image2, 1])
        positive_count += 1

    # Negative pair: different writers
    writer1, writer2 = random.sample(writers, 2)

    image1 = random.choice(writer_groups[writer1])
    image2 = random.choice(writer_groups[writer2])

    pairs.append([image1, image2, 0])
    negative_count += 1

# Save pairs
pairs_df = pd.DataFrame(
    pairs,
    columns=["image1", "image2", "label"]
)

output = Path("dataset/processed/iam_pairs.csv")
pairs_df.to_csv(output, index=False)

print("Pair generation completed!")
print("Positive pairs:", positive_count)
print("Negative pairs:", negative_count)
print("Total pairs:", len(pairs_df))
print("Saved to:", output)
print("\nSample pairs:")
print(pairs_df.head())
