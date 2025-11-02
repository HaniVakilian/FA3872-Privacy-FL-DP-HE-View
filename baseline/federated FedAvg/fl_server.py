# federated/plain_FL/server_fl.py
# Matched server for plain FL (FedAvg strategy, no momentum)
# Saves global model, metrics, and plots per round.

import os, sys, time, psutil
import matplotlib
matplotlib.use("Agg")  # safe for headless servers
import matplotlib.pyplot as plt
from collections import OrderedDict
from typing import List, Tuple
import torch
import pandas as pd
import flwr as fl
from flwr.server.strategy import FedAvg
from flwr.common import parameters_to_ndarrays

# ====== Device ======
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print(f"[SERVER] Using device: {DEVICE}")

process = psutil.Process(os.getpid())

# ====== Import model ======
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), "../pre_federated")))
from emotion_model import EmotionNet

# ====== Global test dataset ======
GLOBAL_TEST_PATH = "../clean_data/test.csv"  # update if needed

# ====== Timestamped output dirs ======
timestamp = time.strftime("%Y%m%d_%H%M%S")
RESULT_DIR = f"results/server_{timestamp}"
PLOT_DIR = f"plots/server_{timestamp}"
MODEL_DIR = "federated/models"

os.makedirs(RESULT_DIR, exist_ok=True)
os.makedirs(PLOT_DIR, exist_ok=True)
os.makedirs(MODEL_DIR, exist_ok=True)

# ====== Weighted average helper ======
def weighted_average(metrics: List[Tuple[int, dict]]) -> dict:
    accuracies = [num_examples * m["accuracy"] for num_examples, m in metrics if "accuracy" in m]
    total_examples = sum(num_examples for num_examples, _ in metrics)
    return {"accuracy": sum(accuracies) / total_examples if total_examples > 0 else 0.0}

# ====== Load global test data ======
def load_global_test():
    df = pd.read_csv(GLOBAL_TEST_PATH)
    X = torch.tensor(df[["HR", "SC"]].values, dtype=torch.float32)
    y = torch.tensor(df["Emo"].values, dtype=torch.long)
    return X, y

def evaluate_global_model(model, X, y):
    model.eval()
    X, y = X.to(DEVICE), y.to(DEVICE)
    with torch.no_grad():
        logits = model(X)
        loss_fn = torch.nn.CrossEntropyLoss()
        loss = loss_fn(logits, y).item()
        preds = torch.argmax(logits, dim=1)
        acc = (preds == y).sum().item() / len(y)
    return loss, acc

# ====== Custom FedAvg Strategy with Global Eval ======
class SaveModelFedAvg(fl.server.strategy.FedAvg):
    def __init__(self, model, X_test, y_test, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.global_model = model
        self.X_test = X_test
        self.y_test = y_test
        self.metrics_log = {"round": [], "global_loss": [], "global_acc": []}

    def aggregate_fit(self, server_round, results, failures):
        aggregated_params, aggregated_metrics = super().aggregate_fit(server_round, results, failures)
        if aggregated_params is not None:
            # Load aggregated parameters
            ndarrays = parameters_to_ndarrays(aggregated_params)
            state_dict = OrderedDict({
                k: torch.tensor(v) for k, v in zip(self.global_model.state_dict().keys(), ndarrays)
            })
            self.global_model.load_state_dict(state_dict)

            # Save global model
            model_path = os.path.join(MODEL_DIR, f"global_model_round{server_round}.pth")
            torch.save(self.global_model.state_dict(), model_path)
            print(f"[SERVER] ✅ Saved global model round {server_round} → {model_path}")

            # Evaluate on unseen data
            loss, acc = evaluate_global_model(self.global_model, self.X_test, self.y_test)
            print(f"[SERVER] 🌍 Global test -> loss={loss:.4f}, acc={acc:.4f}")

            self.metrics_log["round"].append(server_round)
            self.metrics_log["global_loss"].append(loss)
            self.metrics_log["global_acc"].append(acc)

            # Save CSV and plots
            df = pd.DataFrame(self.metrics_log)
            metrics_path = os.path.join(RESULT_DIR, "server_metrics.csv")
            df.to_csv(metrics_path, index=False)

            plt.figure(figsize=(6, 4))
            plt.plot(df["round"], df["global_acc"], label="Global Accuracy", color="blue")
            plt.xlabel("Round")
            plt.ylabel("Accuracy")
            plt.title("Global Accuracy per Round")
            plt.grid(True)
            plt.legend()
            plt.tight_layout()
            plt.savefig(os.path.join(PLOT_DIR, "global_accuracy_trend.png"), dpi=150)
            plt.close()

            plt.figure(figsize=(6, 4))
            plt.plot(df["round"], df["global_loss"], label="Global Loss", color="red")
            plt.xlabel("Round")
            plt.ylabel("Loss")
            plt.title("Global Loss per Round")
            plt.grid(True)
            plt.legend()
            plt.tight_layout()
            plt.savefig(os.path.join(PLOT_DIR, "global_loss_trend.png"), dpi=150)
            plt.close()

        return aggregated_params, aggregated_metrics

# ====== Main ======
if __name__ == "__main__":
    start = time.time()
    mem_before = process.memory_info().rss / (1024 ** 2)
    X_test, y_test = load_global_test()

    strategy = SaveModelFedAvg(
        model=EmotionNet().to(DEVICE),
        X_test=X_test, y_test=y_test,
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

    total_time = time.time() - start
    mem_after = process.memory_info().rss / (1024 ** 2)
    peak_mem = max(mem_before, mem_after)

    with open(os.path.join(RESULT_DIR, "server_resource_log.csv"), "w") as f:
        f.write("TotalTimeSec,PeakMemoryMB\n")
        f.write(f"{total_time:.2f},{peak_mem:.2f}\n")

    print(f"[SERVER] 🕒 Total time {total_time:.2f}s | 💾 Peak memory ~{peak_mem:.2f}MB")
    print(f"[SERVER] Results saved in → {RESULT_DIR} and {PLOT_DIR}")
