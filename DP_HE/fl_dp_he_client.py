# fl_dp_he_client.py — Differential Privacy + Homomorphic Encryption + Federated Learning
# Final integrated version (with runtime DP verification & live terminal metrics)

import json, sys, os, time, psutil, random
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.optim as optim
import flwr as fl
import tenseal as ts
from torch.utils.data import DataLoader, TensorDataset
from sklearn.preprocessing import MinMaxScaler
import matplotlib
matplotlib.use("Agg")
import seaborn as sns
import matplotlib.pyplot as plt
from opacus import PrivacyEngine
from opacus.grad_sample import GradSampleModule

# ====== Reproducibility ======
SEED = 42
random.seed(SEED)
np.random.seed(SEED)
torch.manual_seed(SEED)
if torch.cuda.is_available():
    torch.cuda.manual_seed_all(SEED)

process = psutil.Process(os.getpid())
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), "../baseline/pre_federated")))
from emotion_model import EmotionNet  # 2→64→6

# ====== Client Config ======
client_id = sys.argv[1] if len(sys.argv) > 1 else "client_1"
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

EPOCHS_PER_ROUND = int(os.getenv("EPOCHS_PER_ROUND", "1"))
BATCH_SIZE = int(os.getenv("BATCH_SIZE", "16"))
LR = float(os.getenv("LR", "0.01"))
MOMENTUM = float(os.getenv("MOMENTUM", "0.9"))

# ====== Differential Privacy settings ======
DP_EPSILON = float(os.getenv("DP_EPSILON", "2.0"))
DP_DELTA = float(os.getenv("DP_DELTA", "1e-5"))
DP_MAX_GRAD_NORM = float(os.getenv("DP_MAX_GRAD_NORM", "0.5"))
TOTAL_ROUNDS = int(os.getenv("TOTAL_ROUNDS", "30"))  # must match server rounds

print(f"[{client_id}] Using device: {device}")
print(f"[{client_id}] DP target ε={DP_EPSILON}, δ={DP_DELTA}, max_grad_norm={DP_MAX_GRAD_NORM}")
print(f"[{client_id}] TRAIN: epochs/round={EPOCHS_PER_ROUND}, batch_size={BATCH_SIZE}, LR={LR}")

# ====== Load HE context ======
HERE = os.path.dirname(__file__)
with open(os.path.join(HERE, "he_keys", "ckks_seckey.tenseal"), "rb") as f:
    CONTEXT = ts.context_from(f.read())
try:
    CONTEXT.global_scale = 2**40
except Exception:
    pass

# ====== Directories ======
timestamp = time.strftime("%Y%m%d_%H%M%S")
RESULT_DIR = f"results/{client_id}_{timestamp}"
PLOT_DIR = f"plots/{client_id}_{timestamp}"
os.makedirs(RESULT_DIR, exist_ok=True)
os.makedirs(PLOT_DIR, exist_ok=True)

# ====== Data ======
train_df = pd.read_csv(f"../baseline/clean_data/{client_id}_train.csv")
test_df = pd.read_csv(f"../baseline/clean_data/{client_id}_test.csv")

scaler = MinMaxScaler()
X_train = torch.tensor(scaler.fit_transform(train_df[["HR", "SC"]].values), dtype=torch.float32)
X_test = torch.tensor(scaler.transform(test_df[["HR", "SC"]].values), dtype=torch.float32)
y_train = torch.tensor(train_df["Emo"].values, dtype=torch.long)
y_test = torch.tensor(test_df["Emo"].values, dtype=torch.long)

train_size = len(y_train)
if BATCH_SIZE > train_size:
    print(f"[{client_id}] ⚠️ BATCH_SIZE ({BATCH_SIZE}) > train_size ({train_size}) → adjusting.")
    BATCH_SIZE = train_size

train_loader_base = DataLoader(TensorDataset(X_train, y_train), batch_size=BATCH_SIZE, shuffle=True)
test_loader = DataLoader(TensorDataset(X_test, y_test), batch_size=BATCH_SIZE)
loss_fn = nn.CrossEntropyLoss()

# ====== Utility ======
def peak_mem_cpu():
    return process.memory_info().rss / (1024**2)

def unwrap_bytes(x):
    if isinstance(x, np.ndarray) and x.shape == () and x.dtype.kind in {"S", "O"}:
        x = x.item()
    if isinstance(x, np.bytes_):
        x = x.tobytes()
    return x

def is_wrapped_dp(model):
    return isinstance(model, GradSampleModule)

def norm_key_for(model, key):
    if is_wrapped_dp(model):
        return key if key.startswith("_module.") else "_module." + key
    else:
        return key[len("_module."):] if key.startswith("_module.") else key

# ====== Client ======
class HEClient(fl.client.Client):
    def __init__(self):
        self.model = EmotionNet().to(device)
        self.optimizer = optim.SGD(self.model.parameters(), lr=LR, momentum=MOMENTUM)
        self.he_targets = {"fc1.weight", "fc2.weight"}
        self.round_counter = 0
        self.dp_attached = False
        self.privacy_engine = None
        self.dp_train_loader = train_loader_base
        self.param_shapes = {k: v.shape for k, v in self.model.state_dict().items()}

        self.log = os.path.join(RESULT_DIR, f"{client_id}_metrics.csv")
        with open(self.log, "w") as f:
            f.write("Round,Loss,TrainAcc,TestAcc,TrainTime,EncTime,DecTime,EncMemMB,"
                    "NoiseMult,GradStd,GradMean,Epsilon\n")

        print(f"[{client_id}] 🔐 HE on layers: {sorted(self.he_targets)}")

    # ============ HE helpers ============
    def _encrypt_zero_like(self, shape):
        size = int(np.prod(shape))
        return ts.ckks_vector(CONTEXT, [0.0]*size).serialize()

    def _pack_state(self, sd):
        tensors = []
        for name, val in sd.items():
            arr = val.detach().cpu().numpy().astype(np.float64)
            if name.replace("_module.", "") in self.he_targets:
                enc = ts.ckks_vector(CONTEXT, arr.ravel().tolist())
                tensors.append(enc.serialize())
            else:
                tensors.append(arr.tobytes())
        return tensors

    def _unpack_state(self, tensors):
        sd_new = {}
        for (name, shape), raw in zip(self.param_shapes.items(), tensors):
            raw = unwrap_bytes(raw)
            try:
                if name.replace("_module.", "") in self.he_targets:
                    vec = ts.ckks_vector_from(CONTEXT, raw)
                    arr = np.array(vec.decrypt(), dtype=np.float64).reshape(shape)
                else:
                    arr = np.frombuffer(raw, dtype=np.float64).reshape(shape)
                sd_new[name] = torch.tensor(arr, dtype=torch.float32)
            except Exception as e:
                print(f"[{client_id}] ⚠️ Error decrypting {name}: {e}")
        self.model.load_state_dict(sd_new, strict=False)

    def current_noise_multiplier(self):
        nm = getattr(self.optimizer, "noise_multiplier", None)
        if nm is not None:
            return float(nm)
        nm = getattr(self.privacy_engine, "noise_multiplier", None)
        if nm is not None:
            return float(nm)
        return 0.0

    # ============ FL API ============
    def get_parameters(self, ins):
        tensors = self._pack_state(self.model.state_dict())
        return fl.common.GetParametersRes(
            parameters=fl.common.Parameters(tensors=tensors, tensor_type="he+np"),
            status=fl.common.Status(code=fl.common.Code.OK, message="OK"),
        )

    def fit(self, ins):
        t0 = time.time()
        self._unpack_state(ins.parameters.tensors)
        dec_time = time.time() - t0

        if not self.dp_attached:
            print(f"[{client_id}] Attaching PrivacyEngine (ε={DP_EPSILON})...")
            self.privacy_engine = PrivacyEngine()
            self.model, self.optimizer, self.dp_train_loader = self.privacy_engine.make_private_with_epsilon(
                module=self.model,
                optimizer=self.optimizer,
                data_loader=train_loader_base,
                target_epsilon=DP_EPSILON,
                target_delta=DP_DELTA,
                epochs=TOTAL_ROUNDS * EPOCHS_PER_ROUND,
                max_grad_norm=DP_MAX_GRAD_NORM,
            )
            nm = self.current_noise_multiplier()
            print(f"[{client_id}] ✅ DP attached. noise_multiplier={nm:.4f}")
            self.dp_attached = True

        # ----- DP training -----
        self.model.train()
        t_train0 = time.time()
        last_loss = 0.0
        for _ in range(EPOCHS_PER_ROUND):
            for Xb, yb in self.dp_train_loader:
                self.optimizer.zero_grad()
                out = self.model(Xb.to(device))
                loss = loss_fn(out, yb.to(device))
                loss.backward()
                self.optimizer.step()
                last_loss = loss.item()
        train_time = time.time() - t_train0

        # ----- DP diagnostics -----
        nm = self.current_noise_multiplier()
        grad_mean, grad_std = 0.0, 0.0
        try:
            grads = []
            for p in self.model.parameters():
                if p.grad is not None:
                    grads.append(p.grad.detach().cpu().numpy().ravel())
            grads = np.concatenate(grads)
            grad_std = np.std(grads)
            grad_mean = np.mean(np.abs(grads))
        except Exception:
            pass

        eps_now = np.nan
        try:
            eps_now = self.privacy_engine.get_epsilon(delta=DP_DELTA)
        except Exception:
            pass

        tr_acc = self._evaluate(self.dp_train_loader)
        te_acc = self._evaluate(test_loader)

        print(f"\n[{client_id}] ROUND {self.round_counter+1}")
        print(f"  ε_now={eps_now:.3f} | noise_mult={nm:.4f} | grad_std={grad_std:.6f}")
        print(f"  TrainAcc={tr_acc:.4f} | TestAcc={te_acc:.4f}")
        print(f"  Times: Train={train_time:.2f}s | Dec={dec_time:.2f}s")

        # ----- Encrypt model for sending -----
        mem_before = peak_mem_cpu()
        t_enc0 = time.time()
        tensors = self._pack_state(self.model.state_dict())
        enc_time = time.time() - t_enc0
        mem_after = peak_mem_cpu()
        enc_mem = max(mem_after - mem_before, 0.0)

        # ----- Log -----
        self.round_counter += 1
        with open(self.log, "a") as f:
            f.write(f"{self.round_counter},{last_loss:.6f},{tr_acc:.6f},{te_acc:.6f},"
                    f"{train_time:.4f},{enc_time:.4f},{dec_time:.4f},{enc_mem:.2f},"
                    f"{nm:.4f},{grad_std:.6f},{grad_mean:.6f},{eps_now:.4f}\n")

        metrics = {"train_acc": tr_acc, "test_acc": te_acc, "epsilon": eps_now,
                   "train_time": train_time, "enc_time": enc_time,
                   "dec_time": dec_time, "enc_mem_mb": enc_mem}

        return fl.common.FitRes(
            parameters=fl.common.Parameters(tensors=tensors, tensor_type="he+np"),
            num_examples=len(self.dp_train_loader.dataset),
            metrics=metrics,
            status=fl.common.Status(code=fl.common.Code.OK, message="OK"),
        )

    def evaluate(self, ins):
        self._unpack_state(ins.parameters.tensors)
        loss, acc = self._evaluate(test_loader, ret_loss=True)
        return fl.common.EvaluateRes(
            status=fl.common.Status(code=fl.common.Code.OK, message="OK"),
            loss=loss, num_examples=len(test_loader.dataset),
            metrics={"accuracy": acc},
        )

    def _evaluate(self, loader, ret_loss=False):
        self.model.eval()
        total_loss, correct, total = 0, 0, 0
        with torch.no_grad():
            for X, y in loader:
                logits = self.model(X.to(device))
                loss = loss_fn(logits, y.to(device))
                total_loss += loss.item()
                correct += (logits.argmax(1) == y.to(device)).sum().item()
                total += y.size(0)
        if ret_loss:
            return total_loss / len(loader), correct / total
        return correct / total


if __name__ == "__main__":
    print(f"[{client_id}] 🚀 Starting DP+HE+FL client (ε={DP_EPSILON})")
    fl.client.start_client(server_address="127.0.0.1:8080", client=HEClient())
