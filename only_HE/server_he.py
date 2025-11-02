# server_he.py — Homomorphic Encryption + Federated Learning (FedAvgM)
# Matches FL server strategy, robust byte handling, HE for fc1/fc2 weights only

import os, sys, time, psutil
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from collections import OrderedDict
from typing import List, Tuple
import torch, pandas as pd, numpy as np
import tenseal as ts
import flwr as fl
from flwr.server.strategy import FedAvgM
from flwr.common import Parameters

# ====== Device ======
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print(f"[HE SERVER] Using device: {DEVICE}")

process = psutil.Process(os.getpid())

# ====== Import model ======
HERE = os.path.dirname(__file__)
sys.path.append(os.path.abspath(os.path.join(HERE, "..", "baseline", "pre_federated")))
from emotion_model import EmotionNet  # noqa: E402

# ====== Global test dataset ======
GLOBAL_TEST_PATH = os.path.join(HERE, "..", "baseline", "clean_data", "test.csv")

def load_global_test():
    if not os.path.exists(GLOBAL_TEST_PATH):
        print("[HE SERVER] ⚠️ No global test set found, skipping global eval.")
        return None, None
    df = pd.read_csv(GLOBAL_TEST_PATH)
    X = torch.tensor(df[["HR", "SC"]].values, dtype=torch.float32)
    y = torch.tensor(df["Emo"].values, dtype=torch.long)
    return X, y

def evaluate_global_model(model, X, y):
    if X is None:
        return None, None
    model.eval()
    X, y = X.to(DEVICE), y.to(DEVICE)
    with torch.no_grad():
        logits = model(X)
        loss = torch.nn.CrossEntropyLoss()(logits, y).item()
        acc = (logits.argmax(1) == y).sum().item() / len(y)
    return loss, acc

# ====== HE context ======
with open(os.path.join(HERE, "he_keys", "ckks_seckey.tenseal"), "rb") as f:
    SERVER_CONTEXT = ts.context_from(f.read())
try:
    SERVER_CONTEXT.global_scale = 2**40
except Exception:
    pass

# ====== Output dirs ======
timestamp = time.strftime("%Y%m%d_%H%M%S")
RESULT_DIR = os.path.join(HERE, "results", f"server_{timestamp}")
PLOT_DIR = os.path.join(HERE, "plots", f"server_{timestamp}")
MODEL_DIR = os.path.join(HERE, "models")
os.makedirs(RESULT_DIR, exist_ok=True)
os.makedirs(PLOT_DIR, exist_ok=True)
os.makedirs(MODEL_DIR, exist_ok=True)

# ====== Utils ======
def weighted_average(metrics: List[Tuple[int, dict]]) -> dict:
    accuracies = [n * m["accuracy"] for n, m in metrics if "accuracy" in m]
    total = sum(n for n, _ in metrics)
    return {"accuracy": (sum(accuracies) / total) if total > 0 else 0.0}

def unwrap_bytes(x):
    """Ensure raw bytes before decoding."""
    if isinstance(x, np.ndarray) and x.shape == () and x.dtype.kind in {"S", "O"}:
        x = x.item()
    if isinstance(x, np.bytes_):
        x = x.tobytes()
    return x

# ====== FedAvgM with explicit HE indices ======
class HEFedAvgM(FedAvgM):
    def __init__(self, model, X_test, y_test, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.global_model = model
        self.X_test, self.y_test = X_test, y_test
        self.metrics_log = {"round": [], "global_loss": [], "global_acc": []}

        # Fix param ordering and identify HE indices once
        self.param_names = list(self.global_model.state_dict().keys())
        self.param_shapes = [tuple(t.shape) for t in self.global_model.state_dict().values()]
        self.he_indices = {
            i for i, n in enumerate(self.param_names)
            if (n.startswith("fc1.") or n.startswith("fc2.")) and n.endswith("weight")
        }
        print(f"[HE SERVER] 🔐 HE on: {[self.param_names[i] for i in sorted(self.he_indices)]}")

    def aggregate_fit(self, server_round, results, failures):
        if not results:
            return None, {}

        num_clients = len(results)
        # list of params per index
        tensors_per_param = list(zip(*[fit.parameters.tensors for _, fit in results]))

        aggregated = []
        for i, tensors in enumerate(tensors_per_param):
            if i in self.he_indices:
                # Homomorphic aggregation
                vecs = [ts.ckks_vector_from(SERVER_CONTEXT, unwrap_bytes(t)) for t in tensors]
                s = vecs[0]
                for v in vecs[1:]:
                    s += v
                s *= (1.0 / num_clients)
                aggregated.append(s.serialize())
            else:
                # Plain aggregation
                arrs = [np.frombuffer(unwrap_bytes(t), dtype=np.float64) for t in tensors]
                mean = np.mean(arrs, axis=0)
                aggregated.append(mean.tobytes())

        aggregated_parameters = Parameters(tensors=aggregated, tensor_type="he+np")

        # ----- Build global model for evaluation -----
        ndarrays = []
        for i, raw in enumerate(aggregated):
            raw = unwrap_bytes(raw)
            if i in self.he_indices:
                vec = ts.ckks_vector_from(SERVER_CONTEXT, raw)
                arr = np.array(vec.decrypt(), dtype=np.float64)
            else:
                arr = np.frombuffer(raw, dtype=np.float64)
            ndarrays.append(arr)

        # Reshape and load into model
        new_state = OrderedDict()
        for (name, old_t), shape, arr in zip(
            self.global_model.state_dict().items(), self.param_shapes, ndarrays
        ):
            new_state[name] = torch.tensor(arr, dtype=torch.float32).reshape(shape)
        self.global_model.load_state_dict(new_state, strict=True)

        # ----- Save & evaluate -----
        model_path = os.path.join(MODEL_DIR, f"global_model_round{server_round}.pth")
        torch.save(self.global_model.state_dict(), model_path)
        print(f"[HE SERVER] ✅ Saved global model round {server_round} → {model_path}")

        loss, acc = evaluate_global_model(self.global_model, self.X_test, self.y_test)
        if loss is not None:
            print(f"[HE SERVER] 🌍 Global test -> loss={loss:.4f}, acc={acc:.4f}")
            self.metrics_log["round"].append(server_round)
            self.metrics_log["global_loss"].append(loss)
            self.metrics_log["global_acc"].append(acc)

            df = pd.DataFrame(self.metrics_log)
            df.to_csv(os.path.join(RESULT_DIR, "server_metrics.csv"), index=False)

            # Accuracy plot
            plt.figure(figsize=(6, 4))
            plt.plot(df["round"], df["global_acc"], label="Global Accuracy", color="blue")
            plt.xlabel("Round"); plt.ylabel("Accuracy"); plt.title("Global Accuracy per Round")
            plt.grid(True); plt.legend(); plt.tight_layout()
            plt.savefig(os.path.join(PLOT_DIR, "global_accuracy_trend.png"), dpi=150)
            plt.close()

            # Loss plot
            plt.figure(figsize=(6, 4))
            plt.plot(df["round"], df["global_loss"], label="Global Loss", color="red")
            plt.xlabel("Round"); plt.ylabel("Loss"); plt.title("Global Loss per Round")
            plt.grid(True); plt.legend(); plt.tight_layout()
            plt.savefig(os.path.join(PLOT_DIR, "global_loss_trend.png"), dpi=150)
            plt.close()

        return aggregated_parameters, {}

# ====== Main ======
if __name__ == "__main__":
    start = time.time()
    mem_before = process.memory_info().rss / 1024**2
    X_test, y_test = load_global_test()

    strategy = HEFedAvgM(
        model=EmotionNet().to(DEVICE),
        X_test=X_test, y_test=y_test,
        fraction_fit=1.0, fraction_evaluate=1.0,
        min_fit_clients=3, min_evaluate_clients=3, min_available_clients=3,
        accept_failures=False,
        evaluate_metrics_aggregation_fn=weighted_average,
    )

    fl.server.start_server(
        server_address="0.0.0.0:8080",
        config=fl.server.ServerConfig(num_rounds=30),
        strategy=strategy,
    )

    total_time = time.time() - start
    mem_after = process.memory_info().rss / 1024**2
    with open(os.path.join(RESULT_DIR, "server_resource_log.csv"), "w") as f:
        f.write("TotalTimeSec,PeakMemoryMB\n")
        f.write(f"{total_time:.2f},{max(mem_before, mem_after):.2f}\n")

    print(f"[HE SERVER] 🕒 {total_time:.2f}s | 💾 {max(mem_before, mem_after):.2f}MB")
    print(f"[HE SERVER] Results saved in → {RESULT_DIR} and {PLOT_DIR}")
