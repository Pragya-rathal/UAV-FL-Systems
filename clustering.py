# clustering.py
from sklearn.cluster import KMeans
import numpy as np
import networkx as nx

def kmeans_cluster(devices, k):
    coords = np.array([d.pos for d in devices])
    labels = KMeans(k).fit_predict(coords)
    clusters = {i: [] for i in range(k)}
    for d, l in zip(devices, labels):
        clusters[l].append(d)
    return clusters

def select_cluster_head(cluster):
    return max(cluster, key=lambda d: d.compute)

def build_small_world(devices, p=0.1):
    G = nx.Graph()
    for d in devices:
        G.add_node(d.id)

    for i in range(len(devices)):
        for j in range(i+1, len(devices)):
            if np.random.rand() < p:
                G.add_edge(devices[i].id, devices[j].id)

    return G

def spectral_clustering(G, k):
    L = nx.laplacian_matrix(G).todense()
    eigvals, eigvecs = np.linalg.eigh(L)
    return eigvals, eigvecs[:, 1:k+1]