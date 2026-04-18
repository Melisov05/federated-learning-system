import os

import torch
import torch.nn as nn

from src.config import DEVICE, MODEL_DIR, MODEL_FILENAME
from src.data import get_fashion_mnist_loaders
from src.model import FashionCNN
from src.train_centralized import evaluate


def main():
    train_loader, test_loader = get_fashion_mnist_loaders()

    model_path = os.path.join(MODEL_DIR, MODEL_FILENAME)
    if not os.path.exists(model_path):
        raise FileNotFoundError(
            f"Saved model not found at {model_path}. "
            "Run `python -m src.train_centralized` first."
        )

    model = FashionCNN().to(DEVICE)
    state_dict = torch.load(model_path, map_location=DEVICE)
    model.load_state_dict(state_dict)

    criterion = nn.CrossEntropyLoss()
    test_loss, test_accuracy = evaluate(model, test_loader, criterion)

    print(f"Loaded model from: {model_path}")
    print(f"Test loss: {test_loss:.4f}")
    print(f"Test accuracy: {test_accuracy:.4f}")


if __name__ == "__main__":
    main()
