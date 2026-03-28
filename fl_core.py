# fl_core.py
import torch
from utils import model_to_vector, vector_to_model, fedavg

def local_train(model, loader, epochs, device, optimizer, loss_fn):
    model.train()
    for _ in range(epochs):
        for x, y in loader:
            x, y = x.to(device), y.to(device)
            optimizer.zero_grad()
            loss = loss_fn(model(x), y)
            loss.backward()
            optimizer.step()

def evaluate(model, loader, device):
    model.eval()
    correct, total = 0, 0
    with torch.no_grad():
        for x, y in loader:
            x, y = x.to(device), y.to(device)
            pred = model(x).argmax(1)
            correct += (pred == y).sum().item()
            total += y.size(0)
    return correct / total

def federated_round(global_model, clients, loaders, weights, config):
    updates = []

    for i, model in enumerate(clients):
        local_train(model, loaders[i], config.LOCAL_EPOCHS,
                    config.DEVICE,
                    torch.optim.SGD(model.parameters(), lr=config.LR),
                    torch.nn.CrossEntropyLoss())
        updates.append(model_to_vector(model))

    new_weights = fedavg(updates, weights)
    vector_to_model(global_model, new_weights)

    return new_weights