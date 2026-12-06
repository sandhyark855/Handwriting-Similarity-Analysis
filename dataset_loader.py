
import cv2
import torch
import numpy as np
from torch.utils.data import Dataset
from pathlib import Path


class HandwritingDataset(Dataset):
    def __init__(self, pairs_csv):
        import pandas as pd

        self.data = pd.read_csv(pairs_csv)

    def __len__(self):
        return len(self.data)

    def load_image(self, image_path):
        image = cv2.imread(str(image_path), cv2.IMREAD_GRAYSCALE)

        if image is None:
            raise FileNotFoundError(
                f"Could not load image: {image_path}"
            )

        # Resize image
        image = cv2.resize(image, (128, 128))

        # Normalize pixel values to 0–1
        image = image.astype(np.float32) / 255.0

        # Convert to tensor with channel dimension
        image = torch.tensor(image).unsqueeze(0)

        return image

    def __getitem__(self, index):
        row = self.data.iloc[index]

        image1 = self.load_image(row["image1"])
        image2 = self.load_image(row["image2"])

        label = torch.tensor(
            float(row["label"]),
            dtype=torch.float32
        )

        return image1, image2, label
