# experiments.py
import pandas as pd
import time

def run_experiment(method_name, runner):
    results = []
    for r in range(runner.rounds):
        start = time.time()
        acc, loss, comm = runner.step()
        latency = time.time() - start

        results.append({
            "round": r,
            "accuracy": acc,
            "loss": loss,
            "comm_cost": comm,
            "latency": latency,
            "method": method_name
        })

    df = pd.DataFrame(results)
    df.to_csv(f"{method_name}.csv", index=False)
    return df