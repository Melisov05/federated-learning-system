import torch

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"

DATA_DIR = "data"
MODEL_DIR = "outputs/models"
METRICS_DIR = "outputs/metrics"
MODEL_FILENAME = "fashion_cnn_centralized.pt"
METRICS_FILENAME = "centralized_metrics.json"
FEDERATED_IID_MODEL_FILENAME = "fashion_cnn_federated_iid.pt"
FEDERATED_NON_IID_MODEL_FILENAME = "fashion_cnn_federated_non_iid.pt"
FEDERATED_IID_METRICS_FILENAME = "federated_iid_metrics.json"
FEDERATED_NON_IID_METRICS_FILENAME = "federated_non_iid_metrics.json"

BATCH_SIZE = 64
LEARNING_RATE = 0.001
WEIGHT_DECAY = 0.0001
EPOCHS = 10
RANDOM_SEED = 42
NUM_CLIENTS = 3
LOCAL_EPOCHS = 1
FEDERATED_ROUNDS = 10
PARTICIPATION_RATE = 1.0
DROPOUT_RATE = 0.0
SHARDS_PER_CLIENT = 2
