# Robust HE + FedAvg aggregator (no momentum)
# - Server holds ONLY the public CKKS context (no secret key)
# - Encrypts/aggregates ONLY fc1.weight and fc2.weight (matching clients)
# - Averages HE layers homomorphically; others in plaintext
# - Verifies identical parameter ordering across clients
# - Logs aggregation time and average client metrics

import os, sys, time, json, psutil
from typing import List, Tuple
import numpy as np
import pandas as pd
import torch
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

import flwr as fl
from flwr.common import Parameters, bytes_to_ndarray, ndarray_to_bytes
from flwr.server.strategy import FedAvg
import tenseal as ts

# ===== Model (for param-name reference only) =====
HERE = os.path.dirname(__file__)
BASELINE_PRE = os.path.abspath(os.path.join(HERE, "..", "baseline", "pre_federated"))
sys.path.append(BASELINE_PRE)
from emotion_model import EmotionNet  # noqa: E402

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print(f"[SERVER] Using device: {DEVICE}")

# ===== Load public CKKS context (NO secret key on server) =====
with open(os.path.join(HERE, "he_keys", "ckks_public.tenseal"), "rb") as f:
    SERVER_CONTEXT = ts.context_from(f.read())
try:
    SERVER_CONTEXT.global_scale = 2**40
except Exception:
    pass

# ===== Helpers =====
def unwrap_scalar_bytes(x):
    if isinstance(x, np.ndarray) and x.shape == () and x.dtype.kind in {"S", "O"}:
        x = x.item()
    if isinstance(x, np.bytes_):
        x = x.tobytes()
    return x

def ensure_same_names(across: List[str]) -> Tuple[bool, str]:
    if not across:
        return True, ""
    first = across[0]
    for j, s in enumerate(across[1:], start=2):
        if s != first:
            return False, f"param_names_json mismatch at client {j}"
    return True, ""

# ===== Strategy (FedAvg + HE on fc1/fc2 weights) =====
class HEFedAvg(FedAvg):
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.param_names = None
        self.he_indices = set()
        self.results_dir = "results"
        os.makedirs(self.results_dir, exist_ok=True)

    def _init_param_names_and_he_indices(self, param_names_json: str):
        if self.param_names is None:
            self.param_names = json.loads(param_names_json)
            self.he_indices = {
                i for i, n in enumerate(self.param_names)
                if (n.startswith("fc1.") or n.startswith("fc2.")) and n.endswith("weight")
            }
            print(f"[SERVER] HE active on: {[self.param_names[i] for i in sorted(self.he_indices)]}")

    def aggregate_fit(self, server_round, results, failures):
        if not results:
            return None, {}

        # --- Verify identical parameter order across clients ---
        names_list = [
            fit.metrics["param_names_json"]
            for _, fit in results
            if fit.metrics and fit.metrics.get("param_names_json")
        ]
        ok, msg = ensure_same_names(names_list)
        if not ok:
            raise RuntimeError("Inconsistent parameter ordering across clients: " + msg)

        if names_list:
            self._init_param_names_and_he_indices(names_list[0])
        else:
            # Fallback to local model ordering if a client didn't send names
            self.param_names = list(EmotionNet().state_dict().keys())
            self.he_indices = {
                i for i, n in enumerate(self.param_names)
                if (n.startswith("fc1.") or n.startswith("fc2.")) and n.endswith("weight")
            }
            print("[SERVER] ⚠️ No names in metrics; using local model ordering.")

        num_clients = len(results)
        _, sample = results[0]

        he_t0 = time.time()
        aggregated_tensors = []

        for i in range(len(sample.parameters.tensors)):
            parts = [unwrap_scalar_bytes(fit.parameters.tensors[i]) for _, fit in results]

            if i in self.he_indices:
                # --- HE aggregation: sum and average (no decrypt on server) ---
                vecs = [ts.ckks_vector_from(SERVER_CONTEXT, p) for p in parts]
                s = vecs[0]
                for v in vecs[1:]:
                    s += v
                # Try encoded 1/N vector (preferred), else scalar fallback
                try:
                    slots = s.size()      # some builds expose .size()
                except Exception:
                    try:
                        slots = len(s)    # some expose __len__
                    except Exception:
                        slots = None
                if slots is not None and slots > 0:
                    one_over_n = ts.ckks_vector(SERVER_CONTEXT, [1.0 / num_clients] * slots)
                    s = s * one_over_n
                else:
                    s = s * (1.0 / num_clients)
                aggregated_tensors.append(s.serialize())

            else:
                # --- Plain tensors averaged in clear ---
                arrs = [bytes_to_ndarray(p) for p in parts]
                shape0 = arrs[0].shape
                if any(a.shape != shape0 for a in arrs[1:]):
                    raise RuntimeError(f"Plain tensor shape mismatch at index {i}: {[a.shape for a in arrs]}")
                mean = np.mean(np.stack(arrs, axis=0, dtype=np.float64), axis=0)
                aggregated_tensors.append(ndarray_to_bytes(mean))

        he_time = time.time() - he_t0
        print(f"[SERVER] ✅ Round {server_round} aggregated. HE agg time: {he_time:.4f}s")
        with open(os.path.join(self.results_dir, "server_agg_time.csv"), "a") as f:
            if f.tell() == 0:
                f.write("Round,HEAggTimeSec\n")
            f.write(f"{server_round},{he_time:.6f}\n")

        aggregated_params = Parameters(tensors=aggregated_tensors, tensor_type="mixed/he+np")

        # --- Collect client metrics for quick plotting ---
        rows = []
        for _, fit in results:
            if not fit.metrics:
                continue
            m = fit.metrics
            rows.append({
                "Round": server_round,
                "client_train_acc": m.get("train_acc"),
                "client_test_acc": m.get("test_acc"),
                "client_train_time": m.get("train_time"),
                "client_enc_time": m.get("enc_time"),
                "client_dec_time": m.get("dec_time"),
                "client_enc_mem_mb": m.get("enc_mem_mb"),
            })
        if rows:
            df = pd.DataFrame(rows)
            path = os.path.join(self.results_dir, "server_client_metrics.csv")
            header = not os.path.exists(path)
            df.to_csv(path, mode="a", index=False, header=header)
            grp = df.groupby("Round").agg({"client_test_acc": "mean"}).reset_index()
            plt.figure(figsize=(6, 4))
            plt.plot(grp["Round"], grp["client_test_acc"], lw=2, color="tab:blue", label="Avg client test acc")
            plt.xlabel("Round"); plt.ylabel("Accuracy"); plt.title("Client-Reported Accuracy per Round")
            plt.grid(True); plt.tight_layout()
            plt.savefig(os.path.join(self.results_dir, "global_acc.png"), dpi=150)
            plt.close()

        return aggregated_params, {}

    def configure_fit(self, server_round, parameters, client_manager):
        ins = super().configure_fit(server_round, parameters, client_manager)
        for cfg in ins:
            if hasattr(cfg, "config") and isinstance(cfg.config, dict):
                cfg.config["server_round"] = server_round
        return ins


# ===== Main =====
if __name__ == "__main__":
    start = time.time()
    proc = psutil.Process(os.getpid())
    mem_before = proc.memory_info().rss / 1024 ** 2

    strategy = HEFedAvg(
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
    os.makedirs("results", exist_ok=True)
    with open(os.path.join("results", "server_resource_log.csv"), "w") as f:
        f.write("TotalTimeSec,PeakMemoryMB\n")
        f.write(f"{total:.2f},{max(mem_before, mem_after):.2f}\n")

    print(f"[SERVER] 🕒 {total:.2f}s | 💾 {max(mem_before, mem_after):.2f}MB")
