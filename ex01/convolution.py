#!/usr/bin/env python3
"""Muestra cómo convolución y pooling cambian la forma de una imagen."""

import torch


def convolution_shapes(
    image: "torch.Tensor",
) -> "tuple[torch.Size, torch.Size, torch.Size]":
    """Devuelve las formas de entrada, convolución y max-pooling."""
    assert image.ndim == 3 and image.shape[0] == 1
    batch = image.unsqueeze(0)
    convolution = torch.nn.Conv2d(1, 4, kernel_size=3)
    pooling = torch.nn.MaxPool2d(kernel_size=2, stride=2)
    convolved = convolution(batch)
    pooled = pooling(convolved)
    return batch.shape, convolved.shape, pooled.shape


def main() -> None:
    """Carga una imagen FashionMNIST y muestra cada forma."""
    torch.manual_seed(42)
    import torchvision

    dataset = torchvision.datasets.FashionMNIST(
        root="./data",
        train=True,
        download=True,
        transform=torchvision.transforms.ToTensor(),
    )
    image, _ = dataset[0]
    input_shape, convolution_shape, pooling_shape = convolution_shapes(image)

    print(f"Input shape : {input_shape}")
    print(f"After conv  : {convolution_shape}")
    print(f"After pool  : {pooling_shape}")


if __name__ == "__main__":
    main()
