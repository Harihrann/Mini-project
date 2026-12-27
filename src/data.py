"""Synthetic demonstration dataset utilities.

This module creates artificial image-like patches and clinical values solely
to test the software pipeline. It does NOT contain patient data or a validated
medical imaging dataset.
"""
import numpy as np
import torch
from torch.utils.data import Dataset


CLINICAL_FEATURES = [
    "age_years",
    "idh_mutation_status",
    "atrx_loss_status",
    "mgmt_methylation_status",
    "necrosis_score",
]


def make_synthetic_dataset(n_samples=800, image_size=64, seed=42):
    rng = np.random.default_rng(seed)
    images = np.zeros((n_samples, 3, image_size, image_size), dtype=np.float32)
    clinical = np.zeros((n_samples, 5), dtype=np.float32)
    labels = np.zeros(n_samples, dtype=np.float32)

    yy, xx = np.mgrid[0:image_size, 0:image_size]
    for i in range(n_samples):
        # Balanced synthetic labels: 0 = LGG-like demo class, 1 = GBM-like demo class.
        y = i % 2
        labels[i] = y

        age = np.clip(rng.normal(42 + 14*y, 11), 18, 85)
        idh = rng.binomial(1, 0.72 if y == 0 else 0.20)
        atrx = rng.binomial(1, 0.62 if y == 0 else 0.28)
        mgmt = rng.binomial(1, 0.48 if y == 0 else 0.58)
        necrosis = np.clip(rng.normal(0.25 + 0.48*y, 0.14), 0, 1)
        clinical[i] = [age, idh, atrx, mgmt, necrosis]

        # Procedurally generated textures, not real histopathology.
        density = 0.0009 + 0.0015*y
        img = rng.normal(0.52 - 0.08*y, 0.10, (image_size, image_size))
        n_blobs = int(45 + 85*y)
        for _ in range(n_blobs):
            cx, cy = rng.integers(0, image_size, size=2)
            radius = rng.uniform(1.0, 2.8 + 1.0*y)
            blob = np.exp(-((xx-cx)**2 + (yy-cy)**2)/(2*radius**2))
            img -= density * 95 * blob
        img = np.clip(img, 0, 1)
        # Create three correlated channels to fit a standard CNN input.
        images[i, 0] = img
        images[i, 1] = np.clip(img * 0.94 + rng.normal(0, 0.025, img.shape), 0, 1)
        images[i, 2] = np.clip(img * 0.88 + rng.normal(0, 0.035, img.shape), 0, 1)

    return images, clinical, labels


class MultimodalDataset(Dataset):
    def __init__(self, images, clinical, labels):
        self.images = torch.tensor(images, dtype=torch.float32)
        self.clinical = torch.tensor(clinical, dtype=torch.float32)
        self.labels = torch.tensor(labels, dtype=torch.float32)

    def __len__(self):
        return len(self.labels)

    def __getitem__(self, index):
        return self.images[index], self.clinical[index], self.labels[index]
