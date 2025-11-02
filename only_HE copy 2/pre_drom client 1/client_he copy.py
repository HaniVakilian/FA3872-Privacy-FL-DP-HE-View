# federated/only_HE/client_he.py
import os, sys, time, json, psutil
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.optim as optim
import tenseal as ts
from torch.utils.data import TensorDataset, DataLoader
from sklearn.preprocessing import MinMaxScaler
import flwr as fl
from flwr.common import (
    Parameters,
    bytes_to_ndarray,
    ndarray_to_bytes,
    Code,
    Status,
    GetParametersIns,
    GetParametersRes,
    FitIns,
    FitRes,
    EvaluateIns,
    EvaluateRes,
)

# ===== Model =====
HERE = os.path.dirname(__file__)
BASELINE_PRE = os.path.abspath(os.path.join(HERE, "..", "baseline", "pre_federated"))
sys.path.append(BASELINE_PRE)
from emotion_model import EmotionNet  # noqa: E402

# ===== Load client HE context =====
with open(os.path.join(HERE, "he_keys", "ckks_seckey.tenseal"), "rb") as f:
    CONTEXT = ts.context_from(f.read())

# ===== Helpers =====
def unwrap_scalar_bytes(x):
    """Ensure serialized parameters are pure bytes."""
    if isinstance(x, np.ndarray) and x.shape == () and x.dtype.kind in {"S", "O"}:
        x = x.item()
    if isinstance(x, np.bytes_):
        x = x.tobytes()
    return x


def load_data(client_id):
    """Load local train/test CSVs for each client."""
    data_dir = os.path.join(HERE, "..", "baseline", "clean_data")
    tr = pd.read_csv(os.path.join(data_dir, f"{client_id}_train.csv"))
    te = pd.read_csv(os.path.join(data_dir, f"{client_id}_test.csv"))
    sc = MinMaxScaler()
    Xtr = sc.fit_transform(tr[["HR", "SC"]].values)
    Xte = sc.transform(te[["HR", "SC"]].values)
    ytr, yte = tr["Emo"].astype(int).values, te["Emo"].astype(int).values
    return (
        DataLoader(TensorDataset(torch.tensor(Xtr, dtype=torch.float32), torch.tensor(ytr)), batch_size=32, shuffle=True),
        DataLoader(TensorDataset(torch.tensor(Xte, dtype=torch.float32), torch.tensor(yte)), batch_size=32),
    )


def evaluate_loader(model, loader):
    """Compute loss and accuracy over a DataLoader."""
    model.eval()
    loss_fn = nn.CrossEntropyLoss()
    loss, correct, total = 0.0, 0, 0
    with torch.no_grad():
        for X, y in loader:
            logits = model(X)
            loss += loss_fn(logits, y).item()
            correct += (logits.argmax(1) == y).sum().item()
            total += y.size(0)
    return loss / len(loader), correct / total


def pack_state_dict_as_parameters(state_dict):
    """Serialize model weights, encrypt fc1/fc2 with CKKS."""
    tensors = []
    for name, tensor in state_dict.items():
        arr = tensor.detach().cpu().numpy().astype(np.float64)
        if "fc1" in name or "fc2" in name:
            enc = ts.ckks_vector(CONTEXT, arr.ravel().tolist())
            tensors.append(enc.serialize())
        else:
            tensors.append(ndarray_to_bytes(arr))
    return Parameters(tensors=tensors, tensor_type="mixed/he+np")


def unpack_parameters_into_state_dict(model, params):
    """Deserialize and decrypt mixed HE/plain model parameters."""
    sd = model.state_dict()
    for i, name in enumerate(sd.keys()):
        raw = unwrap_scalar_bytes(params.tensors[i])
        if "fc1" in name or "fc2" in name:
            vec = ts.ckks_vector_from(CONTEXT, raw)
            arr = np.array(vec.decrypt(), dtype=np.float32).reshape(sd[name].shape)
        else:
            arr = bytes_to_ndarray(raw)
        sd[name] = torch.tensor(arr, dtype=torch.float32)
    model.load_state_dict(sd, strict=False)


# ===== Custom Flower Client =====
class HEClient(fl.client.Client):
    def __init__(self, client_id):
        self.client_id = client_id
        self.model = EmotionNet()
        self.train_loader, self.test_loader = load_data(client_id)
        self.opt = optim.Adam(self.model.parameters(), lr=1e-3)
        self.criterion = nn.CrossEntropyLoss()

        os.makedirs("results", exist_ok=True)
        self.log = f"results/{client_id}_metrics.csv"
        if not os.path.exists(self.log):
            with open(self.log, "w") as f:
                f.write("Round,Loss,TrainAcc,TestAcc,EncTime,DecTime,EncMemMB\n")

        self.param_names = list(self.model.state_dict().keys())

    # --- Flower required methods ---
    def get_parameters(self, ins: GetParametersIns) -> GetParametersRes:
        params = pack_state_dict_as_parameters(self.model.state_dict())
        status = Status(code=Code.OK, message="OK")
        return GetParametersRes(parameters=params, status=status)

    def fit(self, ins: FitIns) -> FitRes:
        # --- Decrypt received global params ---
        dec_t = time.time()
        unpack_parameters_into_state_dict(self.model, ins.parameters)
        dec_time = time.time() - dec_t

        # --- Local training ---
        self.model.train()
        last_loss = 0.0
        for X, y in self.train_loader:
            self.opt.zero_grad()
            out = self.model(X)
            loss = self.criterion(out, y)
            loss.backward()
            self.opt.step()
            last_loss = float(loss.item())

        tr_loss, tr_acc = evaluate_loader(self.model, self.train_loader)
        te_loss, te_acc = evaluate_loader(self.model, self.test_loader)

        # --- Encrypt and serialize params ---
        enc_t = time.time()
        mem_before = psutil.Process(os.getpid()).memory_info().rss / 1024**2
        out_params = pack_state_dict_as_parameters(self.model.state_dict())
        enc_time = time.time() - enc_t
        mem_after = psutil.Process(os.getpid()).memory_info().rss / 1024**2
        enc_mem = max(mem_after - mem_before, 0.0)

        # --- Get round number robustly ---
        rnd = -1
        try:
            if hasattr(ins, "config") and isinstance(ins.config, dict):
                if "server_round" in ins.config:
                    rnd = int(ins.config["server_round"])
        except Exception:
            rnd = -1

        # --- Log results ---
        with open(self.log, "a") as f:
            f.write(f"{rnd},{last_loss:.6f},{tr_acc:.6f},{te_acc:.6f},{enc_time:.6f},{dec_time:.6f},{enc_mem:.2f}\n")

        # --- Return FitRes ---
        metrics = {
            "train_acc": float(tr_acc),
            "test_acc": float(te_acc),
            "param_names_json": json.dumps(self.param_names),
        }
        status = Status(code=Code.OK, message="OK")
        return FitRes(parameters=out_params, num_examples=len(self.train_loader.dataset), status=status, metrics=metrics)

    def evaluate(self, ins: EvaluateIns) -> EvaluateRes:
        unpack_parameters_into_state_dict(self.model, ins.parameters)
        loss, acc = evaluate_loader(self.model, self.test_loader)
        status = Status(code=Code.OK, message="OK")
        return EvaluateRes(status=status, loss=float(loss), num_examples=len(self.test_loader.dataset), metrics={"accuracy": float(acc)})


# ===== Main =====
if __name__ == "__main__":
    cid = sys.argv[1] if len(sys.argv) > 1 else "client_1"
    fl.client.start_client(server_address="127.0.0.1:8080", client=HEClient(cid))
