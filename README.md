# TopoFed-UAV  
Topology-Aware Federated Learning for UAV-Assisted IoT Networks

---

## Overview

This repository provides a research-grade simulation framework for evaluating federated learning (FL) strategies in UAV-assisted IoT environments.

We compare three approaches:

1. **Standard Federated Learning (FedAvg)**
2. **Clustered Federated Learning (K-Means-based hierarchical FL)**
3. **Topology-Aware Federated Learning (Graph + Spectral + Compression)**

The goal is to study how **network structure, device heterogeneity, and data distribution** affect convergence, communication efficiency, and scalability.

---

## Key Features

- Realistic **UAV-assisted communication model**
- **Spatial IoT deployment** in 2D
- **Heterogeneous devices** (compute + communication)
- IID and **Non-IID (Dirichlet)** data splits
- CNN training on **MNIST / CIFAR-10**
- Graph-based learning using:
  - Small-world topology
  - Spectral clustering
  - Algebraic connectivity (λ₂)
- **Low-rank model compression**
- Full evaluation pipeline with:
  - Accuracy
  - Loss
  - Communication cost
  - Latency

---

## Methods

### 1. Standard FL (FedAvg)
- Direct communication: devices → UAV
- Global aggregation using FedAvg

---

### 2. Clustered FL (Lightweight)
- Devices grouped via **K-Means**
- Cluster heads selected using:
  - Compute capability
- Hierarchical communication:
  devices → cluster head → UAV

---

### 3. Topology-Aware FL (Advanced)
- Devices modeled as graph **G(V, E)**
- Small-world topology:
  - Local + long-range edges
- Spectral analysis:
  - Laplacian eigenvalues
  - Algebraic connectivity (λ₂)
- Cluster head selection via:
  - Centrality measures
- Communication:
  graph-based aggregation → UAV
- Model updates compressed via **low-rank approximation**

---

## System Model

- 50–100 IoT devices in 2D space
- UAV as central aggregation node
- Distance-based communication latency
- Bandwidth and transmission constraints

---

## Experimental Setup

Experiments are conducted under:

- IID data distribution
- Non-IID data (Dirichlet split)
- Low heterogeneity
- High heterogeneity

---

## Metrics

- Test Accuracy vs Rounds
- Training Loss vs Rounds
- Communication Cost (MB)
- Latency (simulated)
- (Optional) Energy Consumption

---

## Installation

```bash
git clone https://github.com/<your-username>/TopoFed-UAV.git
cd TopoFed-UAV

pip install -r requirements.txt
