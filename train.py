# train.py
from config import *
from utils import set_seed
from data import load_dataset, split_data
from model import CNN
from clustering import *
from compression import *
from fl_core import *
from network import *

def run():
    set_seed(SEED)

    train_data, test_data = load_dataset()
    splits = split_data(train_data, NUM_DEVICES, iid=IID, alpha=DIRICHLET_ALPHA)

    devices = [Device(i, np.random.rand(2)*AREA_SIZE) for i in range(NUM_DEVICES)]
    uav = UAV()

    # Models
    global_model = CNN().to(DEVICE)
    clients = [CNN().to(DEVICE) for _ in range(NUM_DEVICES)]

    # Baseline FL
    print("Running Standard FL...")
    # (direct aggregation)

    # Simple Clustering
    clusters = kmeans_cluster(devices, NUM_CLUSTERS)

    # Topology-aware
    G = build_small_world(devices)
    eigvals, eigvecs = spectral_clustering(G, NUM_CLUSTERS)
    print("Algebraic connectivity λ2:", eigvals[1])

    # Compression example
    vec = model_to_vector(global_model)
    compressed = low_rank_compress(vec)

    print("Done.")