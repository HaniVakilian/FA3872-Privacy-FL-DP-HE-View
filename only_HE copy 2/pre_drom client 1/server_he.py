# federated/only_HE/server_he.py
import os, sys, time, json, psutil
import numpy as np
import pandas as pd
import torch
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from collections import OrderedDict

import flwr as fl
from flwr.common import Parameters, bytes_to_ndarray, ndarray_to_bytes
from flwr.server.strategy import FedAvgM
import tenseal as ts

# ===== Model =====
HERE = os.path.dirname(__file__)
BASELINE_PRE = os.path.abspath(os.path.join(HERE, "..", "baseline", "pre_federated"))
sys.path.append(BASELINE_PRE)
from emotion_model import EmotionNet  # noqa: E402

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print(f"[SERVER] Using device: {DEVICE}")

# ===== Load public CKKS context =====
with open(os.path.join(HERE, "he_keys", "ckks_public.tenseal"), "rb") as f:
    SERVER_CONTEXT = ts.context_from(f.read())

# ===== Helpers =====
def unwrap_scalar_bytes(x):
    # Flower sometimes wraps bytes in 0-dim ndarray/np.bytes_
    if isinstance(x, np.ndarray) and x.shape == () and x.dtype.kind in {"S", "O"}:
        x = x.item()
    if isinstance(x, np.bytes_):
        x = x.tobytes()
    return x

def load_global_test():
    path = os.path.join(HERE, "..", "baseline", "clean_data", "test.csv")
    if not os.path.exists(path):
        print("[WARN] test.csv not found, skipping global eval.")
        return None, None
    df = pd.read_csv(path)
    X = torch.tensor(df[["HR", "SC"]].values, dtype=torch.float32).to(DEVICE)
    y = torch.tensor(df["Emo"].values, dtype=torch.long).to(DEVICE)
    print(f"[SERVER] ✅ Loaded test.csv with {len(df)} samples for evaluation.")
    return X, y

def evaluate_global(model, X, Y):
    if X is None:
        return None, None
    model.eval()
    with torch.no_grad():
        logits = model(X)
        loss = torch.nn.CrossEntropyLoss()(logits, Y).item()
        acc = (torch.argmax(logits, 1) == Y).float().mean().item()
    return loss, acc

# ===== Custom Strategy (FedAvgM + partial HE on fc1 & fc2) =====
class HEFedAvgM(FedAvgM):
    def __init__(self, model, X_test, y_test, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.global_model = model
        self.X_test, self.y_test = X_test, y_test

        self.param_names = None
        self.he_indices = set()            # indices of encrypted params
        self.last_param_names_json = None  # cache from clients
        self._param_names_cache = None     # fallback from model

        # Encrypted tensors we will broadcast next round
        self.enc_fc1_w = None
        self.enc_fc1_b = None
        self.enc_fc2_w = None
        self.enc_fc2_b = None

        os.makedirs("results", exist_ok=True)

    def _init_param_names_and_he_indices(self, param_names_json: str):
        if self.param_names is None:
            self.param_names = json.loads(param_names_json)
            # Encrypt BOTH fc1 and fc2 layers (weights and biases)
            self.he_indices = {
                i for i, n in enumerate(self.param_names)
                if ("fc1" in n) or ("fc2" in n)
            }
            print(f"[SERVER] HE active on: {[self.param_names[i] for i in self.he_indices]}")

    def aggregate_fit(self, server_round, results, failures):
        if not results:
            return None, {}

        # --- Retrieve/calc param_names_json safely ---
        param_names_json = None
        for _, fit in results:
            if fit.metrics and fit.metrics.get("param_names_json"):
                param_names_json = fit.metrics["param_names_json"]
                break

        if param_names_json:
            self.last_param_names_json = param_names_json
        elif self.last_param_names_json:
            param_names_json = self.last_param_names_json
        elif self._param_names_cache:
            param_names_json = json.dumps(self._param_names_cache)
        else:
            self._param_names_cache = list(self.global_model.state_dict().keys())
            param_names_json = json.dumps(self._param_names_cache)
            print("[SERVER] ⚠️ Using fallback param_names_cache (first round).")

        # --- Initialize HE indices for fc1 & fc2 once ---
        self._init_param_names_and_he_indices(param_names_json)

        num_clients = len(results)
        _, sample = results[0]
        aggregated_tensors = []

        # --- Aggregate parameters (HE for fc1/fc2; mean for others) ---
        for i in range(len(sample.parameters.tensors)):
            parts = [unwrap_scalar_bytes(fit.parameters.tensors[i]) for _, fit in results]
            if i in self.he_indices:
                # Homomorphic sum/average with public context
                vecs = [ts.ckks_vector_from(SERVER_CONTEXT, p) for p in parts]
                s = vecs[0]
                for v in vecs[1:]:
                    s += v
                aggregated_tensors.append((s * (1.0 / num_clients)).serialize())
            else:
                arrs = [bytes_to_ndarray(p) for p in parts]
                aggregated_tensors.append(ndarray_to_bytes(np.mean(np.stack(arrs, axis=0), axis=0)))

        aggregated_params = Parameters(tensors=aggregated_tensors, tensor_type="mixed/he+np")

        # --- Save encrypted fc1/fc2 for next round broadcast ---
        for i, name in enumerate(self.param_names):
            if "fc1.weight" in name:
                self.enc_fc1_w = aggregated_tensors[i]
            elif "fc1.bias" in name:
                self.enc_fc1_b = aggregated_tensors[i]
            elif "fc2.weight" in name:
                self.enc_fc2_w = aggregated_tensors[i]
            elif "fc2.bias" in name:
                self.enc_fc2_b = aggregated_tensors[i]

        # --- Aggregate client-side accuracy (server can't decrypt fc*) ---
        client_metrics = []
        for _, fit in results:
            if fit.metrics:
                client_metrics.append((fit.num_examples, fit.metrics))

        if client_metrics:
            avg_acc = np.average(
                [m["test_acc"] for _, m in client_metrics if "test_acc" in m],
                weights=[n for n, m in client_metrics if "test_acc" in m],
            )
        else:
            avg_acc = 0.0

        # --- Log to CSV and plot ---
        csv_path = os.path.join("results", "server_metrics.csv")
        df = pd.DataFrame({"Round": [server_round], "global_acc": [avg_acc]})
        df.to_csv(csv_path, mode="a", index=False, header=not os.path.exists(csv_path))

        data = pd.read_csv(csv_path)
        plt.figure(figsize=(6, 4))
        plt.plot(data["Round"], data["global_acc"], lw=2, color="blue")
        plt.xlabel("Round")
        plt.ylabel("Accuracy")
        plt.title("Global Accuracy per Round (Client Aggregated)")
        plt.grid(True)
        plt.tight_layout()
        plt.savefig(os.path.join("results", "global_acc.png"), dpi=150)
        plt.close()
        print(f"[SERVER] 🌍 Round {server_round}: Aggregated acc={avg_acc:.4f}")

        print(f"[SERVER] ✅ Aggregated round {server_round} (fc1/fc2 encrypted)")
        return aggregated_params, {}

    def configure_fit(self, server_round, parameters, client_manager):
        ins = super().configure_fit(server_round, parameters, client_manager)
        # Attach encrypted fc1/fc2 and round to every client's config
        for cfg in ins:
            if hasattr(cfg, "config") and isinstance(cfg.config, dict):
                cfg.config["enc_fc1_w"] = self.enc_fc1_w
                cfg.config["enc_fc1_b"] = self.enc_fc1_b
                cfg.config["enc_fc2_w"] = self.enc_fc2_w
                cfg.config["enc_fc2_b"] = self.enc_fc2_b
                cfg.config["server_round"] = server_round
        return ins

# ===== Main =====
if __name__ == "__main__":
    start = time.time()
    proc = psutil.Process(os.getpid())
    mem_before = proc.memory_info().rss / 1024 ** 2

    X_test, y_test = load_global_test()
    strategy = HEFedAvgM(
        model=EmotionNet().to(DEVICE),
        X_test=X_test,
        y_test=y_test,
        fraction_fit=1.0,
        fraction_evaluate=1.0,
        min_fit_clients=3,
        min_evaluate_clients=3,
        min_available_clients=3,
    )

    fl.server.start_server(
        server_address="0.0.0.0:8080",
        config=fl.server.ServerConfig(num_rounds=30),
        strategy=strategy,
    )

    total = time.time() - start
    mem_after = proc.memory_info().rss / 1024 ** 2
    with open("results/server_resource_log.csv", "w") as f:
        f.write("TotalTimeSec,PeakMemoryMB\n")
        f.write(f"{total:.2f},{max(mem_before, mem_after):.2f}\n")

    print(f"[SERVER] 🕒 {total:.2f}s | 💾 {max(mem_before, mem_after):.2f}MB")
