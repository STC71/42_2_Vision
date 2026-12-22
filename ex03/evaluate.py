#!/usr/bin/env python3
"""Calcula la matriz de confusión y accuracy por clase en FashionMNIST."""

import torch


class CNN(torch.nn.Module):
    """CNN para las imágenes de 28 por 28 píxeles de FashionMNIST."""

    def __init__(self, num_classes: int = 10) -> None:
        """Construye dos bloques convolucionales y el clasificador."""
        super().__init__()
        self.features = torch.nn.Sequential(
            torch.nn.Conv2d(1, 32, kernel_size=3, padding=1),
            torch.nn.ReLU(),
            torch.nn.MaxPool2d(kernel_size=2),
            torch.nn.Conv2d(32, 64, kernel_size=3, padding=1),
            torch.nn.ReLU(),
            torch.nn.MaxPool2d(kernel_size=2),
        )
        self.classifier = torch.nn.Sequential(
            torch.nn.Flatten(),
            torch.nn.Linear(64 * 7 * 7, 128),
            torch.nn.ReLU(),
            torch.nn.Linear(128, num_classes),
        )

    def forward(self, x: "torch.Tensor") -> "torch.Tensor":
        """Devuelve los logits de clase para las imágenes de entrada."""
        return self.classifier(self.features(x))


def confusion_matrix(
    targets: "torch.Tensor",
    predictions: "torch.Tensor",
    num_classes: int,
) -> "torch.Tensor":
    """Cuenta pares (clase real, clase predicha) sin librerías externas."""
    assert targets.shape == predictions.shape
    indices = targets * num_classes + predictions
    counts = torch.bincount(indices, minlength=num_classes**2)
    return counts.reshape(num_classes, num_classes)


def per_class_accuracy(matrix: "torch.Tensor") -> "torch.Tensor":
    """Calcula accuracy por fila, evitando divisiones entre cero."""
    correct = matrix.diagonal().to(torch.float32)
    totals = matrix.sum(dim=1).clamp_min(1)
    return correct / totals


def load_datasets(root: str) -> tuple:
    """Carga los conjuntos train y test de FashionMNIST."""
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
    """Entrena la CNN y muestra el análisis del conjunto de test."""
    torch.manual_seed(42)
    training, testing = load_datasets("./data")
    train_loader = torch.utils.data.DataLoader(
        training, batch_size=128, shuffle=True
    )
    test_loader = torch.utils.data.DataLoader(
        testing, batch_size=256, shuffle=False
    )
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = CNN().to(device)
    loss_fn = torch.nn.CrossEntropyLoss()
    optimizer = torch.optim.Adam(model.parameters(), lr=0.001)

    for _ in range(3):
        model.train()
        for images, labels in train_loader:
            images = images.to(device)
            labels = labels.to(device)
            optimizer.zero_grad()
            loss = loss_fn(model(images), labels)
            loss.backward()
            optimizer.step()

    model.eval()
    all_targets = []
    all_predictions = []
    with torch.no_grad():
        for images, labels in test_loader:
            predictions = model(images.to(device)).argmax(dim=1)
            all_targets.append(labels)
            all_predictions.append(predictions.cpu())
    targets = torch.cat(all_targets)
    predictions = torch.cat(all_predictions)
    matrix = confusion_matrix(targets, predictions, 10)
    class_accuracies = per_class_accuracy(matrix)

    print(f"Confusion matrix shape: {matrix.shape}")
    print("Per-class accuracy:")
    for class_index, value in enumerate(class_accuracies):
        print(f"  class {class_index}: {value.item():.2f}")
    overall_accuracy = matrix.diagonal().sum().item() / targets.numel()
    print(f"Overall accuracy: {overall_accuracy:.2f}")


if __name__ == "__main__":
    main()
