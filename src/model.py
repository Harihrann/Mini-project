import torch
from torch import nn


class ImageEncoder(nn.Module):
    """Compact CNN encoder for 64x64 histopathology image patches."""
    def __init__(self, embedding_dim=64):
        super().__init__()
        self.features = nn.Sequential(
            nn.Conv2d(3, 16, kernel_size=3, padding=1),
            nn.BatchNorm2d(16),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(2),
            nn.Conv2d(16, 32, kernel_size=3, padding=1),
            nn.BatchNorm2d(32),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(2),
            nn.Conv2d(32, 64, kernel_size=3, padding=1),
            nn.BatchNorm2d(64),
            nn.ReLU(inplace=True),
            nn.AdaptiveAvgPool2d((1, 1)),
            nn.Flatten(),
            nn.Linear(64, embedding_dim),
            nn.ReLU(inplace=True),
            nn.Dropout(0.20),
        )

    def forward(self, x):
        return self.features(x)


class ClinicalEncoder(nn.Module):
    """MLP encoder for five preprocessed clinical/molecular features."""
    def __init__(self, input_dim=5, embedding_dim=64):
        super().__init__()
        self.network = nn.Sequential(
            nn.Linear(input_dim, 32),
            nn.ReLU(inplace=True),
            nn.Dropout(0.10),
            nn.Linear(32, embedding_dim),
            nn.ReLU(inplace=True),
        )

    def forward(self, x):
        return self.network(x)


class AttentionFusionModel(nn.Module):
    """
    Two-modality attention fusion.
    Attention weights are learned from the concatenated modality embeddings.
    """
    def __init__(self, clinical_dim=5, embedding_dim=64):
        super().__init__()
        self.image_encoder = ImageEncoder(embedding_dim)
        self.clinical_encoder = ClinicalEncoder(clinical_dim, embedding_dim)
        self.attention = nn.Sequential(
            nn.Linear(embedding_dim * 2, 32),
            nn.Tanh(),
            nn.Linear(32, 2),
        )
        self.classifier = nn.Sequential(
            nn.Linear(embedding_dim, 32),
            nn.ReLU(inplace=True),
            nn.Dropout(0.20),
            nn.Linear(32, 1),
        )

    def forward(self, image, clinical):
        image_features = self.image_encoder(image)
        clinical_features = self.clinical_encoder(clinical)

        joined = torch.cat([image_features, clinical_features], dim=1)
        weights = torch.softmax(self.attention(joined), dim=1)

        image_weighted = image_features * weights[:, 0:1]
        clinical_weighted = clinical_features * weights[:, 1:2]
        fused = image_weighted + clinical_weighted

        logits = self.classifier(fused).squeeze(1)
        return logits, weights
