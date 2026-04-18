import os
import time

import torch
import torch.nn as nn
import torch.optim as optim
from tqdm import tqdm

from src.config import (
    DEVICE,
    MODEL_DIR,
    METRICS_DIR,
    MODEL_FILENAME,
    METRICS_FILENAME,
    LEARNING_RATE,
    WEIGHT_DECAY,
    EPOCHS,
    RANDOM_SEED
)
from src.data import get_fashion_mnist_loaders
from src.model import FashionCNN
from src.utils import set_seed, save_metrics, count_correct_predictions


def train_one_epoch(model, train_loader, criterion, optimizer, epoch):
    model.train()

    total_loss = 0.0
    total_correct = 0
    total_samples = 0

    progress_bar = tqdm(train_loader, desc=f"Epoch {epoch}")

    for images, labels in progress_bar:
        images = images.to(DEVICE)
        labels = labels.to(DEVICE)

        optimizer.zero_grad()

        logits = model(images)
        loss = criterion(logits, labels)

        loss.backward()
        optimizer.step()

        batch_size = labels.size(0)

        total_loss += loss.item() * batch_size
        total_correct += count_correct_predictions(logits, labels)
        total_samples += batch_size

        avg_loss = total_loss / total_samples
        avg_accuracy = total_correct / total_samples

        progress_bar.set_postfix({
            "loss": f"{avg_loss:.4f}",
            "acc": f"{avg_accuracy:.4f}"
        })

    epoch_loss = total_loss / total_samples
    epoch_accuracy = total_correct / total_samples

    return epoch_loss, epoch_accuracy


def evaluate(model, test_loader, criterion):
    model.eval()

    total_loss = 0.0
    total_correct = 0
    total_samples = 0

    with torch.no_grad():
        for images, labels in test_loader:
            images = images.to(DEVICE)
            labels = labels.to(DEVICE)

            logits = model(images)
            loss = criterion(logits, labels)

            batch_size = labels.size(0)

            total_loss += loss.item() * batch_size
            total_correct += count_correct_predictions(logits, labels)
            total_samples += batch_size

    test_loss = total_loss / total_samples
    test_accuracy = total_correct / total_samples

    return test_loss, test_accuracy


def main():
    os.makedirs(MODEL_DIR, exist_ok=True)
    os.makedirs(METRICS_DIR, exist_ok=True)

    set_seed(RANDOM_SEED)

    print(f"Using device: {DEVICE}")

    train_loader, test_loader = get_fashion_mnist_loaders()

    model = FashionCNN().to(DEVICE)

    criterion = nn.CrossEntropyLoss()
    optimizer = optim.AdamW(
        model.parameters(),
        lr=LEARNING_RATE,
        weight_decay=WEIGHT_DECAY
    )

    metrics = {
        "train_loss": [],
        "train_accuracy": [],
        "test_loss": [],
        "test_accuracy": [],
        "final_test_loss": None,
        "final_test_accuracy": None,
        "best_test_accuracy": 0.0,
        "training_time_seconds": None
    }

    start_time = time.time()

    for epoch in range(1, EPOCHS + 1):
        train_loss, train_accuracy = train_one_epoch(
            model,
            train_loader,
            criterion,
            optimizer,
            epoch
        )

        test_loss, test_accuracy = evaluate(
            model,
            test_loader,
            criterion
        )

        metrics["train_loss"].append(train_loss)
        metrics["train_accuracy"].append(train_accuracy)
        metrics["test_loss"].append(test_loss)
        metrics["test_accuracy"].append(test_accuracy)
        metrics["best_test_accuracy"] = max(
            metrics["best_test_accuracy"],
            test_accuracy
        )

        print(
            f"Epoch {epoch}/{EPOCHS} | "
            f"Train Loss: {train_loss:.4f} | "
            f"Train Acc: {train_accuracy:.4f} | "
            f"Test Loss: {test_loss:.4f} | "
            f"Test Acc: {test_accuracy:.4f}"
        )

    end_time = time.time()
    metrics["training_time_seconds"] = end_time - start_time
    metrics["final_test_loss"] = metrics["test_loss"][-1]
    metrics["final_test_accuracy"] = metrics["test_accuracy"][-1]

    model_path = os.path.join(MODEL_DIR, MODEL_FILENAME)
    metrics_path = os.path.join(METRICS_DIR, METRICS_FILENAME)

    torch.save(model.state_dict(), model_path)
    save_metrics(metrics, metrics_path)

    print(f"Saved model to: {model_path}")
    print(f"Saved metrics to: {metrics_path}")
    print(f"Final test accuracy: {metrics['final_test_accuracy']:.4f}")
    print(f"Best test accuracy: {metrics['best_test_accuracy']:.4f}")
    print(f"Training time: {metrics['training_time_seconds']:.2f} seconds")


if __name__ == "__main__":
    main()
