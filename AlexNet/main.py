import torch
import torch.nn as nn
import torch.optim as optim

import config
from dataset import get_dataloaders
from model import AlexNet
from trainer import train_model, evaluate_model


def main():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}")

    # Data
    train_loader, test_loader = get_dataloaders(batch_size=config.BATCH_SIZE)

    # Model
    model = AlexNet(num_classes=config.NUM_CLASSES, dropout=config.DROPOUT).to(device)

    # Loss & Optimizer
    criterion = nn.CrossEntropyLoss()
    optimizer = optim.Adam(model.parameters(), lr=config.LEARNING_RATE)

    # Train
    train_model(model, train_loader, criterion, optimizer, device, epochs=config.EPOCHS)

    # Evaluate
    accuracy = evaluate_model(model, test_loader, device)
    print(f"Test Accuracy: {accuracy:.2f}%")


if __name__ == "__main__":
    main()