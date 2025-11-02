# server_dp_he.py — Server for DP + HE + FL (Flower, FedAvgM derivative)
# - Aggregates encrypted params (CKKS) for fc1.weight / fc2.weight
# - Averages plaintext params normally
# - Evaluates global model each round and logs

import os, sys, time, psutil
import numpy as np
import pandas as pd
import torch
import flwr as fl
import tenseal as ts
from collections import OrderedDict
from typing import List, Tuple
from flwr.server.strategy import FedAvgM
from flwr.common import Parameters

# ====== Paths / Imports ======
HERE = os.path.dirname(__file__)
sys.path.append(os.path.abspath(os.path.join(HERE, "..", "baseline", "pre_federated")))
from emotion_model import EmotionNet

# ====== Device ======
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print(f"[HE SERVER] Device: {DEVICE}")

# ====== HE Context ======
HE_KEY_PATH = os.path.join(HERE, "he_keys", "ckks_seckey.tenseal")
assert os.path.exists(HE_KEY_PATH), f"HE context not found at {HE_KEY_PATH}"
with open(HE_KEY_PATH, "rb") as f:
    SERVER_CONTEXT = ts.context_from(f.read())
try:
    SERVER_CONTEXT.global_scale = 2**40
except Exception:
    pass

# ====== Output ======
timestamp = time.strftime("%Y%m%d_%H%M%S")
RESULT_ROOT = os.path.join(HERE, "results", f"server_{timestamp}")
MODEL_DIR   = os.path.join(HERE, "models")
os.makedirs(RESULT_ROOT, exist_ok=True)
os.makedirs(MODEL_DIR, exist_ok=True)

process = psutil.Process(os.getpid())

# ====== Global Test (optional) ======
GLOBAL_TEST_PATH = os.path.join(HERE, "..", "baseline", "clean_data", "test.csv")
def load_global_test():
    if not os.path.exists(GLOBAL_TEST_PATH):
        print("[HE SERVER] No global test set found, skipping global evaluation.")
        return None, None
    df = pd.read_csv(GLOBAL_TEST_PATH)
    X = torch.tensor(df[["HR", "SC"]].values, dtype=torch.float32)
    y = torch.tensor(df["Emo"].values, dtype=torch.long)
    return X.to(DEVICE), y.to(DEVICE)

def evaluate_global(model, X, y):
    if X is None:
        return None, None
    model.eval()
    with torch.no_grad():
        logits = model(X)
        loss = torch.nn.CrossEntropyLoss()(logits, y).item()
        acc = (logits.argmax(1) == y).sum().item() / len(y)
    return loss, acc

def unwrap_bytes(x):
    if isinstance(x, np.ndarray) and x.shape == () and x.dtype.kind in {"S", "O"}:
        x = x.item()
    if isinstance(x, np.bytes_):
        x = x.tobytes()
    return x

def weighted_average(metrics: List[Tuple[int, dict]]) -> dict:
    accuracies = [n * m["accuracy"] for n, m in metrics if "accuracy" in m]
    total = sum(n for n, _ in metrics)
    return {"accuracy": (sum(accuracies) / total) if total > 0 else 0.0}

class HEFedAvgM(FedAvgM):
    def __init__(self, model, X_test=None, y_test=None, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.global_model = model
        self.X_test, self.y_test = X_test, y_test

        self.param_names = list(self.global_model.state_dict().keys())
        self.param_shapes = [tuple(t.shape) for t in self.global_model.state_dict().values()]

        # Only encrypt/aggregate these weights
        self.he_indices = {
            i for i, n in enumerate(self.param_names)
            if (n.startswith("fc1.") or n.startswith("fc2.")) and n.endswith("weight")
        }
        print(f"[HE SERVER] HE on: {[self.param_names[i] for i in sorted(self.he_indices)]}")

        # Server logs
        self.metrics = {"round": [], "global_loss": [], "global_acc": []}
        self.metrics_csv = os.path.join(RESULT_ROOT, "server_metrics.csv")

    def aggregate_fit(self, server_round, results, failures):
        if not results:
            return None, {}

        num_clients = len(results)
        per_param = list(zip(*[fit.parameters.tensors for _, fit in results]))
        aggregated = []

        for i, tensors in enumerate(per_param):
            if i in self.he_indices:
                # CKKS average
                vecs = [ts.ckks_vector_from(SERVER_CONTEXT, unwrap_bytes(t)) for t in tensors]
                s = vecs[0]
                for v in vecs[1:]:
                    s += v
                s *= (1.0 / num_clients)
                aggregated.append(s.serialize())
            else:
                # Plain FP64 average (bytes)
                arrs = [np.frombuffer(unwrap_bytes(t), dtype=np.float64) for t in tensors]
                mean = np.mean(arrs, axis=0)
                aggregated.append(mean.tobytes())

        aggregated_parameters = Parameters(tensors=aggregated, tensor_type="he+np")

        # Load into model for optional global eval
        ndarrays = []
        for i, raw in enumerate(aggregated):
            raw = unwrap_bytes(raw)
            if i in self.he_indices:
                vec = ts.ckks_vector_from(SERVER_CONTEXT, raw)
                arr = np.array(vec.decrypt(), dtype=np.float64)
            else:
                arr = np.frombuffer(raw, dtype=np.float64)
            ndarrays.append(arr)

        new_state = OrderedDict()
        for (name, old_t), shape, arr in zip(self.global_model.state_dict().items(), self.param_shapes, ndarrays):
            new_state[name] = torch.tensor(arr, dtype=torch.float32).reshape(shape)
        self.global_model.load_state_dict(new_state, strict=True)

        # Save model
        torch.save(self.global_model.state_dict(), os.path.join(MODEL_DIR, f"global_round{server_round}.pth"))

        # Evaluate
        loss, acc = evaluate_global(self.global_model.to(DEVICE), self.X_test, self.y_test)
        if loss is not None:
            print(f"[HE SERVER] Round {server_round}: global loss={loss:.4f}, acc={acc:.4f}")
            self.metrics["round"].append(server_round)
            self.metrics["global_loss"].append(loss)
            self.metrics["global_acc"].append(acc)
            pd.DataFrame(self.metrics).to_csv(self.metrics_csv, index=False)

        return aggregated_parameters, {}

if __name__ == "__main__":
    start = time.time()
    mem_before = process.memory_info().rss / 1024**2

    X_test, Y_test = load_global_test()
    strategy = HEFedAvgM(
        model=EmotionNet().to(DEVICE),
        X_test=X_test, y_test=Y_test,
        fraction_fit=1.0, fraction_evaluate=1.0,
        min_fit_clients=3, min_evaluate_clients=3, min_available_clients=3,
        accept_failures=False,
        evaluate_metrics_aggregation_fn=weighted_average,
    )

    rounds = int(os.getenv("NUM_ROUNDS", "30"))
    server_addr = os.getenv("SERVER_ADDR", "0.0.0.0:8080")

    print(f"[HE SERVER] Starting Flower server on {server_addr} for {rounds} rounds…")
    fl.server.start_server(
        server_address=server_addr,
        config=fl.server.ServerConfig(num_rounds=rounds),
        strategy=strategy,
    )

    total_time = time.time() - start
    mem_after = process.memory_info().rss / 1024**2
    with open(os.path.join(RESULT_ROOT, "server_resource_log.csv"), "w") as f:
        f.write("TotalTimeSec,PeakMemoryMB\n")
        f.write(f"{total_time:.2f},{max(mem_before, mem_after):.2f}\n")

    print(f"[HE SERVER] Done. Time={total_time:.2f}s | Mem≈{max(mem_before, mem_after):.2f}MB")
