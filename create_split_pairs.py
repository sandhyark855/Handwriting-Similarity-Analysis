
import random
import pandas as pd
from pathlib import Path

random.seed(42)

def generate_pairs(csv_path, output_path, count):
    df = pd.read_csv(csv_path)

    writer_groups = {
        writer: group["image_path"].tolist()
        for writer, group in df.groupby("writer_id")
    }

    eligible_writers = [
        writer for writer, images in writer_groups.items()
        if len(images) >= 2
    ]

    if len(eligible_writers) < 2:
        raise ValueError("Not enough writers to create pairs.")

    pairs = []

    # Generate equal positive and negative pairs
    for _ in range(count):
        # Positive pair: same writer
        writer = random.choice(eligible_writers)
        image1, image2 = random.sample(
            writer_groups[writer], 2
        )
        pairs.append([image1, image2, 1])

        # Negative pair: different writers
        writer1, writer2 = random.sample(
            list(writer_groups.keys()), 2
        )

        image1 = random.choice(writer_groups[writer1])
        image2 = random.choice(writer_groups[writer2])

        pairs.append([image1, image2, 0])

    result = pd.DataFrame(
        pairs,
        columns=["image1", "image2", "label"]
    )

    result.to_csv(output_path, index=False)

    print(f"\nCreated: {output_path}")
    print("Total pairs:", len(result))
    print("Positive:", (result["label"] == 1).sum())
    print("Negative:", (result["label"] == 0).sum())


# Generate pairs independently for each split
generate_pairs(
    "dataset/processed/train.csv",
    "dataset/processed/train_pairs.csv",
    10000
)

generate_pairs(
    "dataset/processed/val.csv",
    "dataset/processed/val_pairs.csv",
    2000
)

generate_pairs(
    "dataset/processed/test.csv",
    "dataset/processed/test_pairs.csv",
    2000
)

print("\nAll split-specific pairs generated!")
