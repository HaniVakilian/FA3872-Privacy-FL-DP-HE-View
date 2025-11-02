# federated/plain_FL/client_fl.py
# Matched FL client (no HE) for valid comparison with HE+FL
# Uses identical model, training, and logging.

import os, sys, time, json, psutil, hashlib, random
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import TensorDataset, DataLoader
from sklearn.preprocessing import MinMaxScaler
import flwr as fl
from flwr.common import (
    Parameters,
    Code,
    Status,
    GetParametersIns,
    GetParametersRes,
    FitIns,
    FitRes,
    EvaluateIns,
    EvaluateRes,
    ndarray_to_bytes,
    bytes_to_ndarray,
)

# ====== Reproducibility ======
SEED = 42
random.seed(SEED)
np.random.seed(SEED)
torch.manual_seed(SEED)
if torch.cuda.is_available():
    torch.cuda.manual_seed_all(SEED)

# ====== Paths ======
HERE = os.path.dirname(__file__)
BASELINE_PRE = os.path.abspath(os.path.join(HERE, "..", "pre_federated"))
sys.path.append(BASELINE_PRE)
from emotion_model import EmotionNet  # noqa: E402

# ====== Config ======
BATCH_SIZE = 32
LR = 1e-3
EPOCHS_PER_ROUND = 3
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# ====== Load Data ======
def load_data(client_id):
    data_dir = os.path.join(HERE, "..", "clean_data")
    tr = pd.read_csv(os.path.join(data_dir, f"{client_id}_train.csv"))
    te = pd.read_csv(os.path.join(data_dir, f"{client_id}_test.csv"))
    sc = MinMaxScaler()
    Xtr = sc.fit_transform(tr[["HR", "SC"]].values)
    Xte = sc.transform(te[["HR", "SC"]].values)
    ytr, yte = tr["Emo"].astype(int).values, te["Emo"].astype(int).values
    train_loader = DataLoader(TensorDataset(torch.tensor(Xtr, dtype=torch.float32), torch.tensor(ytr)), batch_size=BATCH_SIZE, shuffle=True)
    test_loader = DataLoader(TensorDataset(torch.tensor(Xte, dtype=torch.float32), torch.tensor(yte)), batch_size=BATCH_SIZE)
    return train_loader, test_loader

# ====== Evaluation ======
def evaluate_loader(model, loader):
    model.eval()
    loss_fn = nn.CrossEntropyLoss()
    loss, correct, total = 0.0, 0, 0
    with torch.no_grad():
        for X, y in loader:
            X, y = X.to(DEVICE), y.to(DEVICE)
            logits = model(X)
            loss += loss_fn(logits, y).item()
            correct += (logits.argmax(1) == y).sum().item()
            total += y.size(0)
    return loss / max(1, len(loader)), correct / max(total, 1)

# ====== Client ======
class PlainFLClient(fl.client.Client):
    def __init__(self, client_id):
        self.client_id = client_id
        self.model = EmotionNet().to(DEVICE)
        self.train_loader, self.test_loader = load_data(client_id)
        self.opt = optim.Adam(self.model.parameters(), lr=LR)
        self.criterion = nn.CrossEntropyLoss()

        os.makedirs("results", exist_ok=True)
        self.log = f"results/{client_id}_metrics.csv"
        if not os.path.exists(self.log):
            with open(self.log, "w") as f:
                f.write("Round,Loss,TrainAcc,TestAcc,TrainTime,EncTime,DecTime,EncMemMB,ModelChecksum\n")

        self.param_names = tuple(self.model.state_dict().keys())

    def _tensor_checksum(self, state_dict):
        h = hashlib.sha256()
        for name in self.param_names:
            h.update(state_dict[name].detach().cpu().numpy().astype(np.float32, copy=False).tobytes())
        return h.hexdigest()[:16]

    def _pack_state(self, state_dict):
        tensors = [ndarray_to_bytes(v.detach().cpu().numpy()) for v in state_dict.values()]
        return Parameters(tensors=tensors, tensor_type="numpy")

    def _unpack_state(self, params: Parameters):
        tensors = [bytes_to_ndarray(p) for p in params.tensors]
        state_dict = self.model.state_dict()
        for k, v in zip(state_dict.keys(), tensors):
            state_dict[k] = torch.tensor(v, dtype=torch.float32)
        self.model.load_state_dict(state_dict, strict=True)

    def get_parameters(self, ins: GetParametersIns) -> GetParametersRes:
        params = self._pack_state(self.model.state_dict())
        status = Status(code=Code.OK, message="OK")
        return GetParametersRes(parameters=params, status=status)

    def fit(self, ins: FitIns) -> FitRes:
        # load global parameters
        self._unpack_state(ins.parameters)

        # train locally
        t0 = time.time()
        self.model.train()
        for epoch in range(EPOCHS_PER_ROUND):
            for X, y in self.train_loader:
                X, y = X.to(DEVICE), y.to(DEVICE)
                self.opt.zero_grad()
                out = self.model(X)
                loss = self.criterion(out, y)
                loss.backward()
                self.opt.step()
        train_time = time.time() - t0

        tr_loss, tr_acc = evaluate_loader(self.model, self.train_loader)
        te_loss, te_acc = evaluate_loader(self.model, self.test_loader)

        enc_time = 0.0
        dec_time = 0.0
        enc_mem = psutil.Process(os.getpid()).memory_info().rss / 1024**2
        checksum = self._tensor_checksum(self.model.state_dict())

        rnd = int(ins.config.get("server_round", -1)) if hasattr(ins, "config") else -1
        with open(self.log, "a") as f:
            f.write(f"{rnd},{tr_loss:.6f},{tr_acc:.6f},{te_acc:.6f},{train_time:.6f},{enc_time:.6f},{dec_time:.6f},{enc_mem:.2f},{checksum}\n")

        metrics = {
            "train_acc": float(tr_acc),
            "test_acc": float(te_acc),
            "train_time": float(train_time),
            "enc_time": enc_time,
            "dec_time": dec_time,
            "enc_mem_mb": enc_mem,
            "param_names_json": json.dumps(self.param_names),
        }

        status = Status(code=Code.OK, message="OK")
        out_params = self._pack_state(self.model.state_dict())
        return FitRes(parameters=out_params, num_examples=len(self.train_loader.dataset), status=status, metrics=metrics)

    def evaluate(self, ins: EvaluateIns) -> EvaluateRes:
        self._unpack_state(ins.parameters)
        loss, acc = evaluate_loader(self.model, self.test_loader)
        status = Status(code=Code.OK, message="OK")
        return EvaluateRes(status=status, loss=float(loss), num_examples=len(self.test_loader.dataset), metrics={"accuracy": float(acc)})

# ====== Main ======
if __name__ == "__main__":
    cid = sys.argv[1] if len(sys.argv) > 1 else "client_1"
    fl.client.start_client(server_address="127.0.0.1:8080", client=PlainFLClient(cid))
