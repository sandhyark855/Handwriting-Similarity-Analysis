
import torch
import torch.nn as nn


class ContrastiveLoss(nn.Module):
    def __init__(self, margin=1.0):
        super().__init__()
        self.margin = margin

    def forward(self, distance, label):
        # Same writer: minimize distance
        positive_loss = label * torch.pow(distance, 2)

        # Different writers: keep distance above margin
        negative_loss = (1 - label) * torch.pow(
            torch.clamp(self.margin - distance, min=0.0),
            2
        )

        loss = 0.5 * (positive_loss + negative_loss)

        return loss.mean()


if __name__ == "__main__":
    criterion = ContrastiveLoss(margin=1.0)

    distance = torch.tensor([0.2, 1.5])
    label = torch.tensor([1.0, 0.0])

    loss = criterion(distance, label)

    print("Contrastive Loss:", loss.item())
    print("Contrastive loss test successful!")
