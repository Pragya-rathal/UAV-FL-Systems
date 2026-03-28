# network.py
import numpy as np

class Device:
    def __init__(self, id, pos):
        self.id = id
        self.pos = pos
        self.compute = np.random.uniform(0.5, 2.0)

class UAV:
    def __init__(self, pos=(500, 500)):
        self.pos = np.array(pos)

def distance(a, b):
    return np.linalg.norm(a - b)

def latency(dist, bandwidth):
    return dist / bandwidth

def communication_cost(model_size):
    return model_size / 1e6  # MB