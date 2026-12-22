#!/usr/bin/env python3
"""Aplica transfer learning con un ResNet18 preentrenado."""

import torch


def replace_head(
    model: "torch.nn.Module", num_classes: int
) -> "torch.nn.Module":
    """Congela el modelo y sustituye su capa final por una nueva cabeza."""
    for parameter in model.parameters():
        parameter.requires_grad = False
    input_features = model.fc.in_features
    model.fc = torch.nn.Linear(input_features, num_classes)
    return model


def accuracy(
    model: "torch.nn.Module",
    loader: "torch.utils.data.DataLoader",
    device: "torch.device",
) -> float:
    """Calcula accuracy en modo evaluación, sin registrar gradientes."""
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
    """Entrena la cabeza de ResNet18 sobre un subset de CIFAR-10."""
    torch.manual_seed(42)
    import torchvision

    weights = torchvision.models.ResNet18_Weights.DEFAULT
    transform = weights.transforms()
    dataset = torchvision.datasets.CIFAR10(
        root="./data",
        train=True,
        download=True,
        transform=transform,
    )
    selected_indices = torch.randperm(len(dataset))[:4000].tolist()
    subset = torch.utils.data.Subset(dataset, selected_indices)
    train_size = 3200
    training, validation = torch.utils.data.random_split(
        subset,
        [train_size, len(subset) - train_size],
        generator=torch.Generator().manual_seed(42),
    )
    train_loader = torch.utils.data.DataLoader(
        training, batch_size=64, shuffle=True
    )
    validation_loader = torch.utils.data.DataLoader(
        validation, batch_size=128, shuffle=False
    )

    model = torchvision.models.resnet18(weights=weights)
    model = replace_head(model, 10)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = model.to(device)
    loss_fn = torch.nn.CrossEntropyLoss()
    optimizer = torch.optim.Adam(model.fc.parameters(), lr=0.001)

    print("Loaded pre-trained resnet18")
    print("Frozen feature extractor, training new head (10 classes)")
    for epoch in range(2):
        model.train()
        total_loss = 0.0
        total_samples = 0
        for images, labels in train_loader:
            images = images.to(device)
            labels = labels.to(device)
            optimizer.zero_grad()
            loss = loss_fn(model(images), labels)
            loss.backward()
            optimizer.step()
            batch_size = labels.shape[0]
            total_loss += loss.item() * batch_size
            total_samples += batch_size
        print(
            f"Epoch {epoch + 1} | train loss: "
            f"{total_loss / total_samples:.4f}"
        )
    print(
        "Validation accuracy: "
        f"{accuracy(model, validation_loader, device):.2f}"
    )


if __name__ == "__main__":
    main()
