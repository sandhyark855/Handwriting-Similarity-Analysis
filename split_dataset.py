
import pandas as pd
from sklearn.model_selection import train_test_split

# Load image metadata
df = pd.read_csv("dataset/processed/iam_metadata.csv")

# Get unique writer IDs
writers = df["writer_id"].unique()

# 70% training, 15% validation, 15% testing
train_writers, temp_writers = train_test_split(
    writers,
    test_size=0.30,
    random_state=42
)

val_writers, test_writers = train_test_split(
    temp_writers,
    test_size=0.50,
    random_state=42
)

# Create separate image datasets
train_df = df[df["writer_id"].isin(train_writers)]
val_df = df[df["writer_id"].isin(val_writers)]
test_df = df[df["writer_id"].isin(test_writers)]

# Save the splits
train_df.to_csv("dataset/processed/train.csv", index=False)
val_df.to_csv("dataset/processed/val.csv", index=False)
test_df.to_csv("dataset/processed/test.csv", index=False)

print("Writer-level splitting completed!")
print("Training writers:", len(train_writers))
print("Validation writers:", len(val_writers))
print("Testing writers:", len(test_writers))

print("\nImage counts:")
print("Training:", len(train_df))
print("Validation:", len(val_df))
print("Testing:", len(test_df))

# Verify no writer overlap
assert set(train_writers).isdisjoint(val_writers)
assert set(train_writers).isdisjoint(test_writers)
assert set(val_writers).isdisjoint(test_writers)

print("\nNo writer overlap. Split verification passed!")
