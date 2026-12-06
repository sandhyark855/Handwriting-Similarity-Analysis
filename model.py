
import torch
import torch.nn as nn
import torch.nn.functional as F


class CNNEncoder(nn.Module):
    def __init__(self):
        super().__init__()

        self.features = nn.Sequential(
            nn.Conv2d(1, 32, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.MaxPool2d(2),

            nn.Conv2d(32, 64, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.MaxPool2d(2),

            nn.Conv2d(64, 128, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.MaxPool2d(2),

            nn.AdaptiveAvgPool2d((4, 4)),
            nn.Flatten(),

            nn.Linear(128 * 4 * 4, 256),
            nn.ReLU(),

            nn.Linear(256, 128)
        )

    def forward(self, x):
        return self.features(x)


class SiameseNetwork(nn.Module):
    def __init__(self):
        super().__init__()

        # Shared CNN encoder for both images
        self.encoder = CNNEncoder()

    def forward(self, image1, image2):
        output1 = self.encoder(image1)
        output2 = self.encoder(image2)

        distance = F.pairwise_distance(output1, output2)

        return output1, output2, distance


if __name__ == "__main__":
    model = SiameseNetwork()

    image1 = torch.randn(2, 1, 128, 128)
    image2 = torch.randn(2, 1, 128, 128)

    output1, output2, distance = model(image1, image2)

    print("Siamese Network created successfully!")
    print("Feature shape:", output1.shape)
    print("Distance shape:", distance.shape)
    print("Sample distances:", distance)
