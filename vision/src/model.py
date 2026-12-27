import torch
import torch.nn as nn
import torchvision.models as models


class LegoEmbeddingNet(nn.Module):
    """Turns a picture of a brick into numbers that are alike for pictures of the same part."""

    def __init__(self, embedding_dim=128, pretrained=True, network="small"):
        """
        Args:
            embedding_dim: How many numbers
            pretrained: Start from weights trained on ImageNet
            network: 'small' or 'large' MobileNetV3. The large one takes three times as long and sees more detail
        """
        super().__init__()
        self.network = network
        if network == "large":
            weights = models.MobileNet_V3_Large_Weights.DEFAULT if pretrained else None
            self.backbone = models.mobilenet_v3_large(weights=weights)
        else:
            weights = models.MobileNet_V3_Small_Weights.DEFAULT if pretrained else None
            self.backbone = models.mobilenet_v3_small(weights=weights)
        # The last layer gives the embedding instead of ImageNet's classes
        self.backbone.classifier[3] = nn.Linear(self.backbone.classifier[3].in_features, embedding_dim)

    def forward(self, x):
        # x shape: (N, 3, 224, 224)
        x = self.backbone(x)
        # Normalize embeddings to unit length (critical for metric learning!)
        return torch.nn.functional.normalize(x, p=2, dim=1)


def load_model(path, device="cpu"):
    """The model in a file, whichever network it uses, ready for use."""
    weights = torch.load(path, map_location=device)
    network = "large" if weights["backbone.classifier.0.weight"].shape[1] == 960 else "small"
    model = LegoEmbeddingNet(embedding_dim=weights["backbone.classifier.3.weight"].shape[0], pretrained=False, network=network)
    model.load_state_dict(weights)
    return model.to(device).eval()
