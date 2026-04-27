import argparse
import copy
import os
import random
import time

import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader, Subset
from tqdm import tqdm

from src.config import (
    BATCH_SIZE,
    DEVICE,
    DROPOUT_RATE,
    FEDERATED_IID_METRICS_FILENAME,
    FEDERATED_IID_MODEL_FILENAME,
    FEDERATED_NON_IID_METRICS_FILENAME,
    FEDERATED_NON_IID_MODEL_FILENAME,
    FEDERATED_ROUNDS,
    LEARNING_RATE,
    LOCAL_EPOCHS,
    METRICS_DIR,
    MODEL_DIR,
    NUM_CLIENTS,
    PARTICIPATION_RATE,
    RANDOM_SEED,
    SHARDS_PER_CLIENT,
    WEIGHT_DECAY,
)
from src.data import (
    get_fashion_mnist_datasets,
    split_dataset_iid,
    split_dataset_non_iid,
    summarize_client_distributions,
)
from src.model import FashionCNN
from src.train_centralized import evaluate
from src.utils import count_correct_predictions, save_metrics, set_seed


def parse_args():
    parser = argparse.ArgumentParser(description="Train a federated Fashion-MNIST baseline.")
    parser.add_argument("--split", choices=["iid", "non_iid"], default="iid")
    parser.add_argument("--rounds", type=int, default=FEDERATED_ROUNDS)
    parser.add_argument("--num-clients", type=int, default=NUM_CLIENTS)
    parser.add_argument("--local-epochs", type=int, default=LOCAL_EPOCHS)
    parser.add_argument("--participation-rate", type=float, default=PARTICIPATION_RATE)
    parser.add_argument("--dropout-rate", type=float, default=DROPOUT_RATE)
    parser.add_argument("--seed", type=int, default=RANDOM_SEED)
    parser.add_argument("--shards-per-client", type=int, default=SHARDS_PER_CLIENT)
    return parser.parse_args()


def build_client_loader(dataset, indices):
    subset = Subset(dataset, indices)
    return DataLoader(subset, batch_size=BATCH_SIZE, shuffle=True)


def train_local_client(model, train_loader, criterion, optimizer, local_epochs):
    model.train()

    total_loss = 0.0
    total_correct = 0
    total_samples = 0

    for _ in range(local_epochs):
        for images, labels in train_loader:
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

    average_loss = total_loss / total_samples
    average_accuracy = total_correct / total_samples

    return average_loss, average_accuracy


def weighted_average_state_dicts(client_states, client_sizes):
    aggregated_state = copy.deepcopy(client_states[0])
    total_size = sum(client_sizes)

    for key, tensor in aggregated_state.items():
        if torch.is_floating_point(tensor):
            weighted_tensor = torch.zeros_like(tensor)
            for state, client_size in zip(client_states, client_sizes):
                weighted_tensor += state[key] * (client_size / total_size)
            aggregated_state[key] = weighted_tensor
        else:
            aggregated_state[key] = client_states[-1][key]

    return aggregated_state


def get_partition(train_dataset, split, num_clients, shards_per_client, seed):
    if split == "iid":
        return split_dataset_iid(train_dataset, num_clients, seed)
    return split_dataset_non_iid(train_dataset, num_clients, shards_per_client, seed)


def get_output_names(args):
    if args.split == "iid":
        return FEDERATED_IID_MODEL_FILENAME, FEDERATED_IID_METRICS_FILENAME

    if args.participation_rate < 1.0 or args.dropout_rate > 0.0:
        return (
            "fashion_cnn_federated_non_iid_dropout.pt",
            "federated_non_iid_dropout_metrics.json"
        )

    return FEDERATED_NON_IID_MODEL_FILENAME, FEDERATED_NON_IID_METRICS_FILENAME


def main():
    args = parse_args()

    if args.num_clients <= 0:
        raise ValueError("num-clients must be positive.")
    if args.rounds <= 0:
        raise ValueError("rounds must be positive.")
    if args.local_epochs <= 0:
        raise ValueError("local-epochs must be positive.")
    if not 0 < args.participation_rate <= 1:
        raise ValueError("participation-rate must be in the range (0, 1].")
    if not 0 <= args.dropout_rate < 1:
        raise ValueError("dropout-rate must be in the range [0, 1).")

    os.makedirs(MODEL_DIR, exist_ok=True)
    os.makedirs(METRICS_DIR, exist_ok=True)

    set_seed(args.seed)
    random_generator = random.Random(args.seed)

    print(f"Using device: {DEVICE}")
    print(f"Split type: {args.split}")

    train_dataset, test_dataset = get_fashion_mnist_datasets()
    test_loader = DataLoader(test_dataset, batch_size=BATCH_SIZE, shuffle=False)
    client_indices = get_partition(
        train_dataset,
        args.split,
        args.num_clients,
        args.shards_per_client,
        args.seed
    )

    model = FashionCNN().to(DEVICE)
    criterion = nn.CrossEntropyLoss()

    model_filename, metrics_filename = get_output_names(args)
    model_path = os.path.join(MODEL_DIR, model_filename)
    metrics_path = os.path.join(METRICS_DIR, metrics_filename)

    metrics = {
        "split": args.split,
        "num_clients": args.num_clients,
        "rounds": args.rounds,
        "local_epochs": args.local_epochs,
        "participation_rate": args.participation_rate,
        "dropout_rate": args.dropout_rate,
        "client_data_summary": summarize_client_distributions(train_dataset, client_indices),
        "round_metrics": [],
        "final_test_loss": None,
        "final_test_accuracy": None,
        "best_test_accuracy": 0.0,
        "training_time_seconds": None
    }

    start_time = time.time()

    client_ids = list(client_indices.keys())
    selected_count = max(1, int(args.num_clients * args.participation_rate))

    progress_bar = tqdm(range(1, args.rounds + 1), desc="Federated rounds")

    for round_number in progress_bar:
        selected_clients = sorted(random_generator.sample(client_ids, selected_count))
        active_clients = []
        dropped_clients = []

        for client_id in selected_clients:
            if random_generator.random() < args.dropout_rate:
                dropped_clients.append(client_id)
            else:
                active_clients.append(client_id)

        if not active_clients:
            rescued_client = random_generator.choice(selected_clients)
            active_clients.append(rescued_client)
            if rescued_client in dropped_clients:
                dropped_clients.remove(rescued_client)

        client_states = []
        client_sizes = []
        local_losses = []
        local_accuracies = []

        global_state = copy.deepcopy(model.state_dict())

        for client_id in active_clients:
            local_model = FashionCNN().to(DEVICE)
            local_model.load_state_dict(global_state)

            optimizer = optim.AdamW(
                local_model.parameters(),
                lr=LEARNING_RATE,
                weight_decay=WEIGHT_DECAY
            )

            client_loader = build_client_loader(train_dataset, client_indices[client_id])
            local_loss, local_accuracy = train_local_client(
                local_model,
                client_loader,
                criterion,
                optimizer,
                args.local_epochs
            )

            client_states.append(copy.deepcopy(local_model.state_dict()))
            client_sizes.append(len(client_indices[client_id]))
            local_losses.append(local_loss)
            local_accuracies.append(local_accuracy)

        aggregated_state = weighted_average_state_dicts(client_states, client_sizes)
        model.load_state_dict(aggregated_state)

        test_loss, test_accuracy = evaluate(model, test_loader, criterion)
        avg_local_loss = sum(local_losses) / len(local_losses)
        avg_local_accuracy = sum(local_accuracies) / len(local_accuracies)

        metrics["round_metrics"].append({
            "round": round_number,
            "selected_clients": selected_clients,
            "active_clients": active_clients,
            "dropped_clients": dropped_clients,
            "num_updates_used": len(active_clients),
            "avg_local_train_loss": avg_local_loss,
            "avg_local_train_accuracy": avg_local_accuracy,
            "test_loss": test_loss,
            "test_accuracy": test_accuracy
        })
        metrics["best_test_accuracy"] = max(metrics["best_test_accuracy"], test_accuracy)

        progress_bar.set_postfix({
            "test_acc": f"{test_accuracy:.4f}",
            "active": len(active_clients),
            "dropped": len(dropped_clients)
        })

    end_time = time.time()
    metrics["training_time_seconds"] = end_time - start_time
    metrics["final_test_loss"] = metrics["round_metrics"][-1]["test_loss"]
    metrics["final_test_accuracy"] = metrics["round_metrics"][-1]["test_accuracy"]

    torch.save(model.state_dict(), model_path)
    save_metrics(metrics, metrics_path)

    print(f"Saved model to: {model_path}")
    print(f"Saved metrics to: {metrics_path}")
    print(f"Final test accuracy: {metrics['final_test_accuracy']:.4f}")
    print(f"Best test accuracy: {metrics['best_test_accuracy']:.4f}")
    print(f"Training time: {metrics['training_time_seconds']:.2f} seconds")


if __name__ == "__main__":
    main()
