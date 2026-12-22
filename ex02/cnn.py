#!/usr/bin/env python3
"""Entrena una CNN para clasificar FashionMNIST."""

import torch


class CNN(torch.nn.Module):
    """CNN con dos bloques convolucionales y una cabeza clasificadora."""

    def __init__(self, num_classes: int = 10) -> None:
        """Construye las convoluciones y las capas fully connected."""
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
        """Calcula los logits de clase para un batch de imágenes."""
        return self.classifier(self.features(x))


def load_datasets(root: str) -> tuple:
    """Carga FashionMNIST con imágenes convertidas a tensores."""
    import torchvision

    transform = torchvision.transforms.ToTensor()
    training = torchvision.datasets.FashionMNIST(
        root=root, train=True, download=True, transform=transform
    )
    testing = torchvision.datasets.FashionMNIST(
        root=root, train=False, download=True, transform=transform
    )
    return training, testing


def train_epoch(
    model: "torch.nn.Module",
    loader: "torch.utils.data.DataLoader",
    optimizer: "torch.optim.Optimizer",
    loss_fn: "torch.nn.Module",
    device: "torch.device",
) -> float:
    """Entrena una epoch y devuelve la pérdida media por ejemplo."""
    model.train()
    total_loss = 0.0
    total_samples = 0
    for images, labels in loader:
        images = images.to(device)
        labels = labels.to(device)
        optimizer.zero_grad()
        predictions = model(images)
        loss = loss_fn(predictions, labels)
        loss.backward()
        optimizer.step()
        batch_size = labels.shape[0]
        total_loss += loss.item() * batch_size
        total_samples += batch_size
    return total_loss / total_samples


def evaluate(
    model: "torch.nn.Module",
    loader: "torch.utils.data.DataLoader",
    device: "torch.device",
) -> float:
    """Devuelve la accuracy del modelo en un loader sin gradientes."""
    model.eval()
    correct = 0
    total = 0
    with torch.no_grad():
        for images, labels in loader:
            images = images.to(device)
            labels = labels.to(device)
            predictions = model(images).argmax(dim=1)
            correct += (predictions == labels).sum().item()
            total += labels.shape[0]
    return correct / total


def main() -> None:
    """Entrena tres epochs y mide accuracy en el conjunto de test."""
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

    for epoch in range(3):
        mean_loss = train_epoch(
            model, train_loader, optimizer, loss_fn, device
        )
        print(f"Epoch {epoch + 1} | train loss: {mean_loss:.4f}")
    print(f"Test accuracy: {evaluate(model, test_loader, device):.2f}")


if __name__ == "__main__":
    main()
