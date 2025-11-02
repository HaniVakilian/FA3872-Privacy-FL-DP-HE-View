# fl_he_client.py — Homomorphic Encryption + Federated Learning (FedAvgM-compatible)
# Fully matches fl_client.py for fair FL vs FL+HE comparison
# Encrypts only fc1/fc2 weights

import json, sys, os, time, psutil, hashlib, random
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.optim as optim
import flwr as fl
import tenseal as ts
from torch.utils.data import DataLoader, TensorDataset
from sklearn.preprocessing import MinMaxScaler
from sklearn.metrics import confusion_matrix, classification_report
import seaborn as sns
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

# ====== Reproducibility ======
SEED = 42
random.seed(SEED)
np.random.seed(SEED)
torch.manual_seed(SEED)
if torch.cuda.is_available():
    torch.cuda.manual_seed_all(SEED)

process = psutil.Process(os.getpid())
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), "../baseline/pre_federated")))
from emotion_model import EmotionNet

# ====== Client Config ======
client_id = sys.argv[1] if len(sys.argv) > 1 else "client_1"
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

EPOCHS_PER_ROUND = 3
FINE_TUNE_EPOCHS = 2
BATCH_SIZE = 16
LR = 1e-3
WEIGHT_DECAY = 1e-5
NUM_CLASSES = 6
CLASS_NAMES = ["happy", "sad", "angry", "fear", "surprise", "disgust"]

print(f"[{client_id}] Using device: {device}")

# ====== Load HE context ======
HERE = os.path.dirname(__file__)
with open(os.path.join(HERE, "he_keys", "ckks_seckey.tenseal"), "rb") as f:
    CONTEXT = ts.context_from(f.read())
CONTEXT.global_scale = 2**40

# ====== Directories ======
timestamp = time.strftime("%Y%m%d_%H%M%S")
RESULT_DIR = f"results/{client_id}_{timestamp}"
PLOT_DIR = f"plots/{client_id}_{timestamp}"
MODEL_DIR = "models"

os.makedirs(RESULT_DIR, exist_ok=True)
os.makedirs(PLOT_DIR, exist_ok=True)
os.makedirs(MODEL_DIR, exist_ok=True)

# ====== Data ======
train_df = pd.read_csv(f"../baseline/clean_data/{client_id}_train.csv")
test_df = pd.read_csv(f"../baseline/clean_data/{client_id}_test.csv")

scaler = MinMaxScaler()
X_train = torch.tensor(scaler.fit_transform(train_df[["HR", "SC"]].values), dtype=torch.float32)
X_test = torch.tensor(scaler.transform(test_df[["HR", "SC"]].values), dtype=torch.float32)
y_train = torch.tensor(train_df["Emo"].values, dtype=torch.long)
y_test = torch.tensor(test_df["Emo"].values, dtype=torch.long)

train_loader = DataLoader(TensorDataset(X_train, y_train), batch_size=BATCH_SIZE, shuffle=True)
test_loader = DataLoader(TensorDataset(X_test, y_test), batch_size=BATCH_SIZE)
loss_fn = nn.CrossEntropyLoss()

# ====== Utility ======
def peak_mem_cpu():
    return process.memory_info().rss / (1024**2)

def plot_confusion(cm, round_idx):
    plt.figure(figsize=(6, 5))
    sns.heatmap(cm, annot=True, fmt="d", cmap="Blues",
                xticklabels=CLASS_NAMES, yticklabels=CLASS_NAMES)
    plt.xlabel("Predicted")
    plt.ylabel("True")
    plt.title(f"{client_id} – Confusion Matrix (Round {round_idx})")
    plt.tight_layout()
    out = os.path.join(PLOT_DIR, f"{client_id}_cm_round{round_idx}.png")
    plt.savefig(out, dpi=150)
    plt.close()
    return out

def update_accuracy_plot(logs):
    plt.figure(figsize=(6, 4))
    plt.bar(logs["round"], logs["accuracy"], color="#4e79a7")
    plt.ylim(0, 1)
    plt.xlabel("Round")
    plt.ylabel("Accuracy")
    plt.title(f"{client_id} – Test Accuracy per Round")
    plt.tight_layout()
    out = os.path.join(PLOT_DIR, f"{client_id}_accuracy_bar.png")
    plt.savefig(out, dpi=150)
    plt.close()

def unwrap_bytes(x):
    if isinstance(x, np.ndarray) and x.shape == () and x.dtype.kind in {"S", "O"}:
        x = x.item()
    if isinstance(x, np.bytes_):
        x = x.tobytes()
    return x

# ====== Client Class ======
class HEClient(fl.client.Client):
    def __init__(self):
        self.model = EmotionNet().to(device)
        self.optimizer = optim.Adam(self.model.parameters(), lr=LR, weight_decay=WEIGHT_DECAY)
        self.round_counter = 0
        sd = self.model.state_dict()
        self.param_names = list(sd.keys())
        self.param_shapes = {k: v.shape for k, v in sd.items()}
        self.log = os.path.join(RESULT_DIR, f"{client_id}_metrics.csv")
        with open(self.log, "w") as f:
            f.write("Round,Loss,TrainAcc,TestAcc,TrainTime,EncTime,DecTime,EncMemMB\n")

    def _pack_state(self, sd):
        tensors = []
        slots = 8192 // 2
        for name in self.param_names:
            arr = sd[name].detach().cpu().numpy().astype(np.float64)
            if "fc1.weight" in name or "fc2.weight" in name:
                enc = ts.ckks_vector(CONTEXT, arr.ravel().tolist())
                tensors.append(enc.serialize())
            else:
                tensors.append(arr.tobytes())
        return tensors

    def _unpack_state(self, tensors):
        new_sd = {}
        for name, raw in zip(self.param_names, tensors):
            raw = unwrap_bytes(raw)
            if "fc1.weight" in name or "fc2.weight" in name:
                vec = ts.ckks_vector_from(CONTEXT, raw)
                arr = np.array(vec.decrypt(), dtype=np.float64).reshape(self.param_shapes[name])
            else:
                arr = np.frombuffer(raw, dtype=np.float64).reshape(self.param_shapes[name])
            new_sd[name] = torch.tensor(arr, dtype=torch.float32)
        self.model.load_state_dict(new_sd, strict=True)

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

        self.model.train()
        t_train0 = time.time()
        for _ in range(EPOCHS_PER_ROUND):
            for Xb, yb in train_loader:
                self.optimizer.zero_grad()
                out = self.model(Xb)
                loss = loss_fn(out, yb)
                loss.backward()
                self.optimizer.step()
        train_time = time.time() - t_train0

        tr_acc = self._evaluate(train_loader)
        te_acc = self._evaluate(test_loader)

        mem_before = peak_mem_cpu()
        t_enc0 = time.time()
        tensors = self._pack_state(self.model.state_dict())
        enc_time = time.time() - t_enc0
        mem_after = peak_mem_cpu()
        enc_mem = max(mem_after - mem_before, 0.0)

        self.round_counter += 1
        with open(self.log, "a") as f:
            f.write(f"{self.round_counter},{loss.item():.6f},{tr_acc:.6f},{te_acc:.6f},{train_time:.4f},{enc_time:.4f},{dec_time:.4f},{enc_mem:.2f}\n")

        metrics = {
            "train_acc": tr_acc,
            "test_acc": te_acc,
            "train_time": train_time,
            "enc_time": enc_time,
            "dec_time": dec_time,
            "enc_mem_mb": enc_mem,
        }

        return fl.common.FitRes(
            parameters=fl.common.Parameters(tensors=tensors, tensor_type="he+np"),
            num_examples=len(train_loader.dataset),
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
                logits = self.model(X)
                loss = loss_fn(logits, y)
                total_loss += loss.item()
                correct += (logits.argmax(1) == y).sum().item()
                total += y.size(0)
        if ret_loss:
            return total_loss / len(loader), correct / total
        return correct / total


if __name__ == "__main__":
    fl.client.start_client(server_address="127.0.0.1:8080", client=HEClient())
