"""
Federated Learning Client with Differential Privacy (DP + FL, no HE)
- Uses Opacus PrivacyEngine with fixed ε, δ, grad_norm
- Compatible with newer Opacus (noise_multiplier retrieval)
- Reads client_id from CLI: python fl_dp_client.py client_1
- Logs ε_now, noise_multiplier, train/test accuracy, time, memory per round
- Uses MinMaxScaler like the HE client for apples-to-apples comparison
"""

import os, sys, time, psutil, numpy as np, pandas as pd
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader, TensorDataset
from sklearn.preprocessing import MinMaxScaler
from opacus import PrivacyEngine
import flwr as fl

# ======= CLI / IDs =======
CLIENT_ID = sys.argv[1] if len(sys.argv) > 1 else "client_1"
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# ======= Training / DP hyperparams (fair across configs) =======
EPOCHS_PER_ROUND = 1
BATCH_SIZE = 16
LR = 0.01
MOMENTUM = 0.9
TOTAL_ROUNDS = 30  # must match server rounds for ε calibration

DP_EPSILON = 2.0
DP_DELTA = 1e-5
DP_MAX_GRAD_NORM = 0.5

# ======= Model (import your EmotionNet) =======
# Keep the same pathing as your HE client:
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), "../baseline/pre_federated")))
from emotion_model import EmotionNet  # 2->64->6

# ======= Data (same normalization as HE client) =======
train_csv = f"../../baseline/clean_data/{CLIENT_ID}_train.csv"
test_csv  = f"../../baseline/clean_data/{CLIENT_ID}_test.csv"
train_df = pd.read_csv(train_csv)
test_df  = pd.read_csv(test_csv)

scaler = MinMaxScaler()
X_train = torch.tensor(scaler.fit_transform(train_df[["HR", "SC"]].values), dtype=torch.float32)
X_test  = torch.tensor(scaler.transform(test_df[["HR", "SC"]].values), dtype=torch.float32)
y_train = torch.tensor(train_df["Emo"].values, dtype=torch.long)
y_test  = torch.tensor(test_df["Emo"].values, dtype=torch.long)

train_loader_base = DataLoader(TensorDataset(X_train, y_train), batch_size=BATCH_SIZE, shuffle=True)
test_loader       = DataLoader(TensorDataset(X_test, y_test), batch_size=BATCH_SIZE, shuffle=False)

# ======= Utils =======
process = psutil.Process(os.getpid())
loss_fn = nn.CrossEntropyLoss()

def noise_multiplier_of(privacy_engine, optimizer):
    nm = getattr(privacy_engine, "noise_multiplier", None)
    if nm is None:
        nm = getattr(optimizer, "noise_multiplier", None)
    try:
        return float(nm) if nm is not None else None
    except Exception:
        return None

# ======= Flower client =======
class DPClient(fl.client.NumPyClient):
    def __init__(self):
        super().__init__()
        self.model = EmotionNet().to(DEVICE)
        self.optimizer = optim.SGD(self.model.parameters(), lr=LR, momentum=MOMENTUM)
        self.train_loader = train_loader_base
        self.privacy_engine = PrivacyEngine()  # secure_mode=False (faster). For final prod, set True.
        self.model, self.optimizer, self.train_loader = self.privacy_engine.make_private_with_epsilon(
            module=self.model,
            optimizer=self.optimizer,
            data_loader=self.train_loader,
            target_epsilon=DP_EPSILON,
            target_delta=DP_DELTA,
            epochs=EPOCHS_PER_ROUND * TOTAL_ROUNDS,
            max_grad_norm=DP_MAX_GRAD_NORM,
        )
        nm = noise_multiplier_of(self.privacy_engine, self.optimizer)
        if nm is None:
            print(f"[{CLIENT_ID}] ✅ DP attached (noise_multiplier not directly available)")
        else:
            print(f"[{CLIENT_ID}] ✅ DP attached, noise_multiplier={nm:.4f}")
        # logging
        os.makedirs("results", exist_ok=True)
        self.log_path = f"results/{CLIENT_ID}_dp_metrics.csv"
        with open(self.log_path, "w") as f:
            f.write("Round,Loss,TrainAcc,TestAcc,TrainTime,MemMB,EpsilonNow,NoiseMultiplier\n")
        self.round_idx = 0

    # NumPyClient API
    def get_parameters(self, config):
        return [v.detach().cpu().numpy() for v in self.model.state_dict().values()]

    def set_parameters(self, parameters):
        state_dict = {k: torch.tensor(v) for k, v in zip(self.model.state_dict().keys(), parameters)}
        self.model.load_state_dict(state_dict, strict=True)

    def fit(self, parameters, config):
        self.set_parameters(parameters)
        self.model.train()
        start_t = time.time()
        start_m = process.memory_info().rss / 1024**2
        total_loss, correct, total = 0.0, 0, 0

        # one epoch per round (fairness)
        for Xb, yb in self.train_loader:
            Xb, yb = Xb.to(DEVICE), yb.to(DEVICE)
            self.optimizer.zero_grad()
            out = self.model(Xb)
            loss = loss_fn(out, yb)
            loss.backward()
            self.optimizer.step()
            total_loss += loss.item()
            correct += (out.argmax(1) == yb).sum().item()
            total += yb.size(0)

        train_time = time.time() - start_t
        mem_used = max(0.0, (process.memory_info().rss / 1024**2) - start_m)
        train_acc = correct / total if total > 0 else 0.0

        # evaluate on this client's test set
        test_acc = self._eval_acc(test_loader)

        # privacy accounting
        try:
            eps_now = self.privacy_engine.get_epsilon(delta=DP_DELTA)
        except Exception:
            eps_now = float("nan")
        nm = noise_multiplier_of(self.privacy_engine, self.optimizer)

        self.round_idx += 1
        print(f"[{CLIENT_ID}] ROUND {self.round_idx} | "
              f"ε_now={eps_now:.3f} | noise_mult={nm if nm is not None else 'NA'} | "
              f"TrainAcc={train_acc:.4f} | TestAcc={test_acc:.4f} | "
              f"Time={train_time:.2f}s | MemΔ={mem_used:.2f}MB")

        with open(self.log_path, "a") as f:
            f.write(f"{self.round_idx},{total_loss:.6f},{train_acc:.6f},{test_acc:.6f},"
                    f"{train_time:.4f},{mem_used:.2f},{eps_now:.3f},{(nm if nm is not None else -1):.4f}\n")

        return self.get_parameters({}), len(train_loader_base.dataset), {}

    def evaluate(self, parameters, config):
        self.set_parameters(parameters)
        loss, acc = self._eval_loss_acc(test_loader)
        return float(loss), len(test_loader.dataset), {"accuracy": float(acc)}

    # helpers
    def _eval_acc(self, loader):
        self.model.eval()
        correct, total = 0, 0
        with torch.no_grad():
            for X, y in loader:
                X, y = X.to(DEVICE), y.to(DEVICE)
                out = self.model(X)
                correct += (out.argmax(1) == y).sum().item()
                total += y.size(0)
        return correct / total if total > 0 else 0.0

    def _eval_loss_acc(self, loader):
        self.model.eval()
        total_loss, correct, total = 0.0, 0, 0
        with torch.no_grad():
            for X, y in loader:
                X, y = X.to(DEVICE), y.to(DEVICE)
                out = self.model(X)
                loss = loss_fn(out, y)
                total_loss += loss.item()
                correct += (out.argmax(1) == y).sum().item()
                total += y.size(0)
        acc = correct / total if total > 0 else 0.0
        return total_loss / max(1, len(loader)), acc

if __name__ == "__main__":
    print(f"[{CLIENT_ID}] Using device: {DEVICE}")
    print(f"[{CLIENT_ID}] DP target ε={DP_EPSILON}, δ={DP_DELTA}, max_grad_norm={DP_MAX_GRAD_NORM}")
    print(f"[{CLIENT_ID}] TRAIN: epochs/round={EPOCHS_PER_ROUND}, batch_size={BATCH_SIZE}, LR={LR}, momentum={MOMENTUM}")
    print(f"[{CLIENT_ID}] 🚀 Starting DP+FL client (no HE)…")
    fl.client.start_numpy_client(server_address="127.0.0.1:8080", client=DPClient())
