#!/usr/bin/env python3
"""Carga FashionMNIST y muestra sus propiedades principales."""

import torch


def load_datasets(root: str) -> tuple:
    """Descarga o carga FashionMNIST y devuelve train y test."""
    import torchvision

    transform = torchvision.transforms.ToTensor()
    training = torchvision.datasets.FashionMNIST(
        root=root, train=True, download=True, transform=transform
    )
    testing = torchvision.datasets.FashionMNIST(
        root=root, train=False, download=True, transform=transform
    )
    return training, testing


def main() -> None:
    """Imprime tamaños, forma de imagen y número de clases."""
    torch.manual_seed(42)
    training, testing = load_datasets("./data")
    image, _ = training[0]

    print(f"Training samples: {len(training)}")
    print(f"Test samples: {len(testing)}")
    print(f"Image shape: {image.shape}")
    print(f"Number of classes: {len(training.classes)}")


if __name__ == "__main__":
    main()
