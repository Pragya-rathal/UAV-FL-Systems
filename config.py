# config.py
import torch

SEED = 42
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"

NUM_DEVICES = 80
ROUNDS = 50
LOCAL_EPOCHS = 2
BATCH_SIZE = 32
LR = 0.01

IID = False
DIRICHLET_ALPHA = 0.5

AREA_SIZE = 1000  # 2D space

# Communication
BANDWIDTH = 1e6  # bits/sec
NOISE = 1e-9
TX_POWER = 0.1

# Clustering
NUM_CLUSTERS = 8

# Compression
LOW_RANK = 0.2