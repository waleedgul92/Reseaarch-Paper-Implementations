import torch
import torch.nn as nn
from torch.utils.data import DataLoader


def train_model(
    model: nn.Module,
    train_loader: DataLoader,
    criterion: nn.Module,
    optimizer: torch.optim.Optimizer,
    device: torch.device,
    epochs: int = 5
) -> None:
    """
    Train the model for a given number of epochs.

    Args:
        model: The neural network to train.
        train_loader: DataLoader for training data.
        criterion: Loss function.
        optimizer: Optimizer for parameter updates.
        device: Device to run training on (CPU or CUDA).
        epochs: Number of training epochs.
    """
    for epoch in range(epochs):
        model.train()
        running_loss = 0.0
        correct = 0
        total = 0

        for images, labels in train_loader:
            images, labels = images.to(device), labels.to(device)

            optimizer.zero_grad()
            outputs = model(images)
            loss = criterion(outputs, labels)
            loss.backward()
            optimizer.step()

            running_loss += loss.item() * images.size(0)
            _, predicted = torch.max(outputs.data, 1)
            total += labels.size(0)
            correct += (predicted == labels).sum().item()

        epoch_loss = running_loss / total
        epoch_acc = 100 * correct / total
        print(f"Epoch [{epoch + 1}/{epochs}] | Loss: {epoch_loss:.4f} | Training Accuracy: {epoch_acc:.2f}%")


def evaluate_model(
    model: nn.Module,
    test_loader: DataLoader,
    device: torch.device
) -> float:
    """
    Evaluate the model on the test set.

    Args:
        model: The trained neural network.
        test_loader: DataLoader for test data.
        device: Device to run evaluation on (CPU or CUDA).

    Returns:
        Test accuracy as a percentage (float).
    """
    model.eval()
    correct = 0
    total = 0

    with torch.no_grad():
        for images, labels in test_loader:
            images, labels = images.to(device), labels.to(device)
            outputs = model(images)
            _, predicted = torch.max(outputs.data, 1)
            total += labels.size(0)
            correct += (predicted == labels).sum().item()

    if total == 0:
        return 0.0

    return 100 * correct / total