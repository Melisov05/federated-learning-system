import torch

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"

DATA_DIR = "data"
MODEL_DIR = "outputs/models"
METRICS_DIR = "outputs/metrics"
MODEL_FILENAME = "fashion_cnn_centralized.pt"
METRICS_FILENAME = "centralized_metrics.json"

BATCH_SIZE = 64
LEARNING_RATE = 0.001
WEIGHT_DECAY = 0.0001
EPOCHS = 10
RANDOM_SEED = 42
