import random
from collections import Counter

from torch.utils.data import DataLoader
from torchvision import datasets, transforms

from src.config import DATA_DIR, BATCH_SIZE


def _build_transform():
    return transforms.Compose([
        transforms.ToTensor(),
        transforms.Normalize((0.5,), (0.5,))
    ])


def get_fashion_mnist_datasets():
    transform = _build_transform()

    train_dataset = datasets.FashionMNIST(
        root=DATA_DIR,
        train=True,
        download=True,
        transform=transform
    )

    test_dataset = datasets.FashionMNIST(
        root=DATA_DIR,
        train=False,
        download=True,
        transform=transform
    )

    return train_dataset, test_dataset


def get_fashion_mnist_loaders():
    train_dataset, test_dataset = get_fashion_mnist_datasets()

    train_loader = DataLoader(
        train_dataset,
        batch_size=BATCH_SIZE,
        shuffle=True
    )

    test_loader = DataLoader(
        test_dataset,
        batch_size=BATCH_SIZE,
        shuffle=False
    )

    return train_loader, test_loader


def split_dataset_iid(dataset, num_clients, seed):
    generator = random.Random(seed)
    indices = list(range(len(dataset)))
    generator.shuffle(indices)

    base_size = len(indices) // num_clients
    remainder = len(indices) % num_clients
    client_indices = {}
    start = 0

    for client_id in range(num_clients):
        client_size = base_size + (1 if client_id < remainder else 0)
        end = start + client_size
        client_indices[client_id] = indices[start:end]
        start = end

    return client_indices


def split_dataset_non_iid(dataset, num_clients, shards_per_client, seed):
    if shards_per_client * num_clients <= 0:
        raise ValueError("Total number of shards must be positive.")

    total_shards = num_clients * shards_per_client
    if len(dataset) < total_shards:
        raise ValueError("Dataset is too small for the requested shard split.")

    labels = dataset.targets.tolist()
    sorted_indices = [index for index, _ in sorted(enumerate(labels), key=lambda item: item[1])]
    shard_size = len(sorted_indices) // total_shards

    if shard_size == 0:
        raise ValueError("Shard size became zero; reduce the shard count.")

    shards = []
    for shard_id in range(total_shards):
        start = shard_id * shard_size
        end = (shard_id + 1) * shard_size if shard_id < total_shards - 1 else len(sorted_indices)
        shards.append(sorted_indices[start:end])

    generator = random.Random(seed)
    generator.shuffle(shards)

    client_indices = {}
    for client_id in range(num_clients):
        start = client_id * shards_per_client
        end = start + shards_per_client
        client_shards = shards[start:end]
        client_indices[client_id] = [index for shard in client_shards for index in shard]

    return client_indices


def summarize_client_distributions(dataset, client_indices):
    labels = dataset.targets.tolist()
    summary = {}

    for client_id, indices in client_indices.items():
        distribution = Counter(labels[index] for index in indices)
        summary[str(client_id)] = {
            "num_samples": len(indices),
            "label_counts": dict(sorted(distribution.items()))
        }

    return summary
