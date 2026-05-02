import argparse
import io
import random
import time

import requests
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader

from src.config import (
    BATCH_SIZE,
    DEVICE,
    LEARNING_RATE,
    LOCAL_EPOCHS,
    NUM_CLIENTS,
    RANDOM_SEED,
    SHARDS_PER_CLIENT,
    WEIGHT_DECAY,
)
from src.data import (
    get_fashion_mnist_datasets,
    split_dataset_iid,
    split_dataset_non_iid,
)
from src.model import FashionCNN
from src.utils import count_correct_predictions, set_seed


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("--server-ip",       default="127.0.0.1")
    parser.add_argument("--port",            type=int, default=5000)
    parser.add_argument("--client-id",       default="client_1")
    parser.add_argument("--split",           choices=["iid", "non_iid"], default="iid")
    parser.add_argument("--num-clients",     type=int, default=NUM_CLIENTS)
    parser.add_argument("--local-epochs",    type=int, default=LOCAL_EPOCHS)
    parser.add_argument("--seed",            type=int, default=RANDOM_SEED)
    parser.add_argument("--shards-per-client", type=int, default=SHARDS_PER_CLIENT)
    parser.add_argument("--dropout-rate",    type=float, default=0.0)
    parser.add_argument("--poll-interval",   type=float, default=2.0,
                        help="Seconds between status polls")
    return parser.parse_args()


def get_my_indices(train_dataset, client_id, num_clients, split, shards_per_client, seed):
    """Partition dataset and return indices for this client."""
    if split == "iid":
        all_indices = split_dataset_iid(train_dataset, num_clients, seed)
    else:
        all_indices = split_dataset_non_iid(train_dataset, num_clients, shards_per_client, seed)

    try:
        idx = int(client_id.split("_")[-1]) - 1
    except ValueError as error:
        raise ValueError(
            "client-id must end with a numeric suffix, for example client_1."
        ) from error

    keys = sorted(all_indices.keys())
    if idx < 0 or idx >= len(keys):
        raise ValueError(
            f"client-id {client_id} is out of range for num-clients={num_clients}."
        )
    return all_indices[keys[idx]]


def train_local(model, indices, train_dataset, local_epochs):
    from torch.utils.data import Subset
    loader = DataLoader(Subset(train_dataset, indices),
                        batch_size=BATCH_SIZE, shuffle=True)
    criterion = nn.CrossEntropyLoss()
    optimizer = optim.AdamW(model.parameters(),
                            lr=LEARNING_RATE, weight_decay=WEIGHT_DECAY)
    model.train()
    total_loss, total_correct, total_samples = 0.0, 0, 0

    for _ in range(local_epochs):
        for images, labels in loader:
            images, labels = images.to(DEVICE), labels.to(DEVICE)
            optimizer.zero_grad()
            logits = model(images)
            loss   = criterion(logits, labels)
            loss.backward()
            optimizer.step()
            bs = labels.size(0)
            total_loss    += loss.item() * bs
            total_correct += count_correct_predictions(logits, labels)
            total_samples += bs

    avg_loss = total_loss / total_samples
    avg_acc  = total_correct / total_samples
    return avg_loss, avg_acc, len(indices)


def state_dict_to_bytes(sd):
    buf = io.BytesIO()
    torch.save(sd, buf)
    return buf.getvalue()


def bytes_to_state_dict(b):
    buf = io.BytesIO(b)
    # weights_only=False needed for PyTorch 2.6+
    return torch.load(buf, map_location=DEVICE, weights_only=False)


def main():
    args = parse_args()
    if args.num_clients <= 0:
        raise ValueError("num-clients must be positive.")
    if args.local_epochs <= 0:
        raise ValueError("local-epochs must be positive.")
    if not 0 <= args.dropout_rate < 1:
        raise ValueError("dropout-rate must be in the range [0, 1).")

    set_seed(args.seed)
    client_rng = random.Random(args.seed + int(args.client_id.split("_")[-1]))

    base_url = f"http://{args.server_ip}:{args.port}"
    print(f"[{args.client_id}] Connecting to server at {base_url}")

    
    train_dataset, _ = get_fashion_mnist_datasets()
    my_indices = get_my_indices(
        train_dataset,
        args.client_id,
        args.num_clients,
        args.split,
        args.shards_per_client,
        args.seed,
    )
    data_size = len(my_indices)
    print(f"[{args.client_id}] Local data size: {data_size} samples  (split={args.split})")

    while True:
        try:
            resp = requests.post(f"{base_url}/register",
                                 json={"client_id": args.client_id,
                                       "data_size": data_size,
                                       "split": args.split,
                                       "num_clients": args.num_clients,
                                       "seed": args.seed,
                                       "shards_per_client": args.shards_per_client,
                                       "local_epochs": args.local_epochs},
                                 timeout=10)
            if resp.status_code == 200:
                print(f"[{args.client_id}] Registered successfully.")
                break
            else:
                print(f"[{args.client_id}] Registration failed: {resp.text}. Retrying...")
        except requests.exceptions.ConnectionError:
            print(f"[{args.client_id}] Server not reachable yet, retrying in 3s...")
        time.sleep(3)

    model = FashionCNN().to(DEVICE)
    current_round = 0

    while True:
        try:
            resp = requests.get(
                f"{base_url}/get_model",
                headers={"X-Client-Id": args.client_id},
                timeout=30
            )
        except requests.exceptions.ConnectionError:
            print(f"[{args.client_id}] Lost connection, retrying...")
            time.sleep(args.poll_interval)
            continue

        status = resp.headers.get("X-Status", "")
        content_type = resp.headers.get("Content-Type", "")

        # Server is not ready yet
        if resp.status_code == 202:
            time.sleep(args.poll_interval)
            continue

        # Training finished
        if status == "done":
            print(f"[{args.client_id}] Server says training is done. Exiting.")
            break

        # Server returned JSON instead of model bytes — not ready yet
        if "application/octet-stream" not in content_type:
            time.sleep(args.poll_interval)
            continue

        rnd = int(resp.headers.get("X-Round", 0))

        # Same round as before — wait for next round
        if rnd == current_round:
            time.sleep(args.poll_interval)
            continue

        if client_rng.random() < args.dropout_rate:
            current_round = rnd
            print(f"[{args.client_id}] Round {rnd} — simulating dropout, no update will be sent.")
            time.sleep(args.poll_interval)
            continue

        # Load global model
        global_sd = bytes_to_state_dict(resp.content)
        model.load_state_dict(global_sd)
        current_round = rnd

        print(f"[{args.client_id}] Round {rnd} — starting local training...")
        local_loss, local_acc, n = train_local(
            model, my_indices, train_dataset, args.local_epochs
        )
        print(f"[{args.client_id}] Round {rnd} — local loss={local_loss:.4f}  acc={local_acc:.4f}")

        # Submit update
        model_bytes = state_dict_to_bytes(model.state_dict())
        try:
            resp = requests.post(
                f"{base_url}/submit_update",
                data=model_bytes,
                headers={
                    "Content-Type":  "application/octet-stream",
                    "X-Client-Id":   args.client_id,
                    "X-Data-Size":   str(n),
                    "X-Round":       str(rnd),
                },
                timeout=60,
            )
            if resp.status_code == 200:
                print(f"[{args.client_id}] Round {rnd} — update submitted ✓")
            else:
                print(f"[{args.client_id}] Submit failed: {resp.text}")
        except requests.exceptions.ConnectionError as e:
            print(f"[{args.client_id}] Failed to submit: {e}")

    print(f"[{args.client_id}] Done.")


if __name__ == "__main__":
    main()
