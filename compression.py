# compression.py
import torch

def low_rank_compress(vec, rank_ratio=0.2):
    k = int(len(vec) * rank_ratio)
    idx = torch.topk(vec.abs(), k).indices
    compressed = torch.zeros_like(vec)
    compressed[idx] = vec[idx]
    return compressed