# data.py
import torch
from torchvision import datasets, transforms
import numpy as np

def load_dataset(name="MNIST"):
    transform = transforms.Compose([transforms.ToTensor()])
    if name == "MNIST":
        train = datasets.MNIST("./data", train=True, download=True, transform=transform)
        test = datasets.MNIST("./data", train=False, download=True, transform=transform)
    return train, test

def split_data(dataset, num_clients, iid=True, alpha=0.5):
    data = [[] for _ in range(num_clients)]
    labels = np.array(dataset.targets)

    if iid:
        idxs = np.random.permutation(len(dataset))
        splits = np.array_split(idxs, num_clients)
        for i in range(num_clients):
            data[i] = splits[i]

    else:
        num_classes = len(np.unique(labels))
        class_indices = [np.where(labels == i)[0] for i in range(num_classes)]

        for c in class_indices:
            proportions = np.random.dirichlet([alpha]*num_clients)
            proportions = (np.cumsum(proportions)*len(c)).astype(int)[:-1]
            split = np.split(c, proportions)
            for i in range(num_clients):
                data[i].extend(split[i])

    return data