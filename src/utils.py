import json
import random
import numpy as np
import torch


def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


def save_metrics(metrics, path):
    with open(path, "w") as file:
        json.dump(metrics, file, indent=4)


def count_correct_predictions(logits, labels):
    predictions = torch.argmax(logits, dim=1)
    correct = (predictions == labels).sum().item()
    return correct