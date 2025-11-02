# fl_server.py — works with DP clients (no server changes needed for DP)

import os, sys, time, psutil, torch
import flwr as fl
from typing import List, Tuple
from flwr.server.strategy import FedAvgM
from flwr.common import parameters_to_ndarrays
from collections import OrderedDict

process = psutil.Process(os.getpid())

# ---- Model import: use the shared model in ../pre_federated
import os, sys
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), "../baseline/pre_federated")))
from emotion_model import EmotionNet

# ---- Output dirs
RESULT_DIR = "results"
MODEL_DIR = "federated/models"
os.makedirs(RESULT_DIR, exist_ok=True)
os.makedirs(MODEL_DIR, exist_ok=True)

# ---- Weighted Accuracy Aggregator
def weighted_average(metrics: List[Tuple[int, dict]]) -> dict:
    acc_sum = 0.0
    n_sum = 0
    for num_examples, m in metrics:
        if m is None or "accuracy" not in m:
            continue
        acc_sum += num_examples * m["accuracy"]
        n_sum  += num_examples
    return {"accuracy": (acc_sum / n_sum) if n_sum > 0 else 0.0}

# ---- Custom Strategy saving the global model
class SaveModelFedAvgM(FedAvgM):
    def __init__(self, model, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.global_model = model

    def aggregate_fit(self, server_round, results, failures):
        aggregated_parameters, aggregated_metrics = super().aggregate_fit(server_round, results, failures)

        if aggregated_parameters is not None:
            ndarrays = parameters_to_ndarrays(aggregated_parameters)
            state_dict = OrderedDict({
                k: torch.tensor(v) for k, v in zip(self.global_model.state_dict().keys(), ndarrays)
            })
            self.global_model.load_state_dict(state_dict)
            model_path = os.path.join(MODEL_DIR, f"global_model_round{server_round}.pth")
            torch.save(self.global_model.state_dict(), model_path)
            print(f"✅ Saved global model at round {server_round} → {model_path}")

        return aggregated_parameters, aggregated_metrics

    def aggregate_evaluate(self, server_round, results, failures):
        aggregated = super().aggregate_evaluate(server_round, results, failures)

        # Weighted accuracy from client evals
        num_total = 0
        acc_weighted_sum = 0.0
        for _, res in results:
            if res is None:
                continue
            n = getattr(res, "num_examples", 0)
            acc = res.metrics.get("accuracy", None) if hasattr(res, "metrics") else None
            if acc is not None:
                acc_weighted_sum += acc * n
                num_total += n
        acc_global = (acc_weighted_sum / num_total) if num_total > 0 else 0.0

        # Loss from aggregated (depends on Flower version)
        loss_global = None
        if aggregated is not None:
            # aggregated is a tuple like (loss, metrics) in many versions
            try:
                loss_global = float(aggregated[0])
            except Exception:
                loss_global = None

        # Append CSV with header if new
        metrics_path = os.path.join(RESULT_DIR, "server_metrics.csv")
        write_header = not os.path.exists(metrics_path)
        with open(metrics_path, "a") as f:
            if write_header:
                f.write("round,global_loss,global_acc\n")
            f.write(f"{server_round},{(loss_global if loss_global is not None else 0.0):.6f},{acc_global:.6f}\n")

        return aggregated

# ---- Server launcher
if __name__ == "__main__":
    start_time = time.time()
    mem_before = process.memory_info().rss / (1024 ** 2)  # MB

    strategy = SaveModelFedAvgM(
        model=EmotionNet(),                 # keep on CPU; fine for aggregation/saving
        fraction_fit=1.0,
        fraction_evaluate=1.0,
        min_fit_clients=3,
        min_evaluate_clients=3,
        min_available_clients=3,
        accept_failures=False,
        evaluate_metrics_aggregation_fn=weighted_average,
    )

    fl.server.start_server(
        server_address="0.0.0.0:8080",
        config=fl.server.ServerConfig(num_rounds=30),
        strategy=strategy,
    )

    total_time = time.time() - start_time
    mem_after = process.memory_info().rss / (1024 ** 2)
    peak_memory = max(mem_before, mem_after)

    print(f"[SERVER] Total training time: {total_time:.2f} seconds")
    print(f"[SERVER] Approx peak memory usage: {peak_memory:.2f} MB")

    reslog = os.path.join(RESULT_DIR, "server_resource_log.csv")
    write_header = not os.path.exists(reslog)
    with open(reslog, "w") as f:
        f.write("TotalTimeSec,PeakMemoryMB\n")
        f.write(f"{total_time:.2f},{peak_memory:.2f}\n")
