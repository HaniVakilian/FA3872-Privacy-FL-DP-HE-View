# federated/only_HE/client_he.py
# HE client mirroring non-HE FL schedule:
# - 3 local epochs per round
# - 2 fine-tune epochs inside evaluate()
# - batch size 16
# - encrypt only fc1.weight / fc2.weight
# - Adam + CrossEntropy
# - logs time, memory, accuracy

import os, sys, time, json, psutil, hashlib, random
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

# ===== Config to mirror your non-HE settings =====
EPOCHS_PER_ROUND = 3
FINE_TUNE_EPOCHS = 2
BATCH_SIZE = 16
LR = 1e-3

# ===== Reproducibility =====
SEED = 42
random.seed(SEED)
np.random.seed(SEED)
torch.manual_seed(SEED)
if torch.cuda.is_available():
    torch.cuda.manual_seed_all(SEED)

# ===== Model =====
HERE = os.path.dirname(__file__)
BASELINE_PRE = os.path.abspath(os.path.join(HERE, "..", "baseline", "pre_federated"))
sys.path.append(BASELINE_PRE)
from emotion_model import EmotionNet  # noqa: E402

# ===== Load client HE context (client holds secret key) =====
with open(os.path.join(HERE, "he_keys", "ckks_seckey.tenseal"), "rb") as f:
    CONTEXT = ts.context_from(f.read())
CONTEXT.global_scale = 2**40

# ===== Helpers =====
def unwrap_scalar_bytes(x):
    if isinstance(x, np.ndarray) and x.shape == () and x.dtype.kind in {"S", "O"}:
        x = x.item()
    if isinstance(x, np.bytes_):
        x = x.tobytes()
    return x

def load_data(client_id):
    data_dir = os.path.join(HERE, "..", "baseline", "clean_data")
    tr = pd.read_csv(os.path.join(data_dir, f"{client_id}_train.csv"))
    te = pd.read_csv(os.path.join(data_dir, f"{client_id}_test.csv"))

    # Keep MinMaxScaler (you can switch to raw features if you want exact parity)
    sc = MinMaxScaler()
    Xtr = sc.fit_transform(tr[["HR", "SC"]].values)
    Xte = sc.transform(te[["HR", "SC"]].values)
    ytr, yte = tr["Emo"].astype(int).values, te["Emo"].astype(int).values

    train_loader = DataLoader(
        TensorDataset(torch.tensor(Xtr, dtype=torch.float32), torch.tensor(ytr)),
        batch_size=BATCH_SIZE, shuffle=True
    )
    test_loader = DataLoader(
        TensorDataset(torch.tensor(Xte, dtype=torch.float32), torch.tensor(yte)),
        batch_size=BATCH_SIZE
    )
    return train_loader, test_loader

def evaluate_loader(model, loader, loss_fn):
    model.eval()
    loss, correct, total = 0.0, 0, 0
    with torch.no_grad():
        for X, y in loader:
            logits = model(X)
            loss += loss_fn(logits, y).item()
            correct += (logits.argmax(1) == y).sum().item()
            total += y.size(0)
    return (loss / max(len(loader), 1)), (correct / max(total, 1))

# ===== Custom Flower Client =====
class HEClient(fl.client.Client):
    def __init__(self, client_id):
        self.client_id = client_id
        self.model = EmotionNet()
        self.train_loader, self.test_loader = load_data(client_id)
        self.opt = optim.Adam(self.model.parameters(), lr=LR)
        self.criterion = nn.CrossEntropyLoss()

        sd = self.model.state_dict()
        self.param_names = tuple(sd.keys())
        self.param_shapes = {k: tuple(v.shape) for k, v in sd.items()}

        os.makedirs("results", exist_ok=True)
        self.log = f"results/{client_id}_metrics.csv"
        if not os.path.exists(self.log):
            with open(self.log, "w") as f:
                f.write("Round,Loss,TrainAcc,TestAcc,TrainTime,EncTime,DecTime,EncMemMB,ModelChecksum\n")

    # ---------- Parameter handling ----------
    def _tensor_checksum(self, state_dict):
        h = hashlib.sha256()
        for name in self.param_names:
            h.update(state_dict[name].detach().cpu().numpy().astype(np.float32, copy=False).tobytes())
        return h.hexdigest()[:16]

    def _pack_state(self, state_dict):
        tensors = []
        slots = 8192 // 2  # 4096 slots
        for name in self.param_names:
            arr64 = state_dict[name].detach().cpu().numpy().astype(np.float64, copy=False)
            if ("fc1.weight" in name) or ("fc2.weight" in name):
                if arr64.size > slots:
                    raise RuntimeError(f"{name} has {arr64.size} elements > {slots} slots; implement chunking.")
                enc = ts.ckks_vector(CONTEXT, arr64.ravel().tolist())
                tensors.append(enc.serialize())
            else:
                tensors.append(ndarray_to_bytes(arr64))
        return Parameters(tensors=tensors, tensor_type="mixed/he+np")

    def _unpack_into_model(self, params: Parameters):
        if len(params.tensors) != len(self.param_names):
            raise RuntimeError(f"Param count mismatch: got {len(params.tensors)} tensors for {len(self.param_names)} names")
        new_sd = {}
        for i, name in enumerate(self.param_names):
            raw = unwrap_scalar_bytes(params.tensors[i])
            if ("fc1.weight" in name) or ("fc2.weight" in name):
                vec = ts.ckks_vector_from(CONTEXT, raw)
                flat64 = np.array(vec.decrypt(), dtype=np.float64)
                arr32 = flat64.reshape(self.param_shapes[name]).astype(np.float32, copy=False)
            else:
                arr32 = bytes_to_ndarray(raw).astype(np.float32, copy=False)
            new_sd[name] = torch.from_numpy(arr32)
        self.model.load_state_dict(new_sd, strict=True)

    # ---------- Flower required methods ----------
    def get_parameters(self, ins: GetParametersIns) -> GetParametersRes:
        params = self._pack_state(self.model.state_dict())
        status = Status(code=Code.OK, message="OK")
        return GetParametersRes(parameters=params, status=status)

    def fit(self, ins: FitIns) -> FitRes:
        # decrypt received global params
        t0 = time.time()
        self._unpack_into_model(ins.parameters)
        dec_time = time.time() - t0

        # local training: EPOCHS_PER_ROUND (=3 like your non-HE client)
        t_train0 = time.time()
        self.model.train()
        last_loss = 0.0
        for _ in range(EPOCHS_PER_ROUND):
            for X, y in self.train_loader:
                self.opt.zero_grad()
                out = self.model(X)
                loss = self.criterion(out, y)
                loss.backward()
                self.opt.step()
                last_loss = float(loss.item())
        train_time = time.time() - t_train0

        # evaluate on local train/test
        tr_loss, tr_acc = evaluate_loader(self.model, self.train_loader, self.criterion)
        te_loss, te_acc = evaluate_loader(self.model, self.test_loader, self.criterion)

        # encrypt updated weights
        mem_before = psutil.Process(os.getpid()).memory_info().rss / 1024**2
        t_enc0 = time.time()
        out_params = self._pack_state(self.model.state_dict())
        enc_time = time.time() - t_enc0
        mem_after = psutil.Process(os.getpid()).memory_info().rss / 1024**2
        enc_mem = max(mem_after - mem_before, 0.0)

        rnd = -1
        try:
            if hasattr(ins, "config") and isinstance(ins.config, dict):
                if "server_round" in ins.config:
                    rnd = int(ins.config["server_round"])
        except Exception:
            rnd = -1

        checksum = self._tensor_checksum(self.model.state_dict())
        with open(self.log, "a") as f:
            f.write(f"{rnd},{last_loss:.6f},{tr_acc:.6f},{te_acc:.6f},{train_time:.6f},{enc_time:.6f},{dec_time:.6f},{enc_mem:.2f},{checksum}\n")

        metrics = {
            "train_acc": float(tr_acc),
            "test_acc": float(te_acc),
            "train_time": float(train_time),
            "enc_time": float(enc_time),
            "dec_time": float(dec_time),
            "enc_mem_mb": float(enc_mem),
            "param_names_json": json.dumps(self.param_names),
        }
        status = Status(code=Code.OK, message="OK")
        return FitRes(parameters=out_params, num_examples=len(self.train_loader.dataset), status=status, metrics=metrics)

    def evaluate(self, ins: EvaluateIns) -> EvaluateRes:
        # load global params from server
        self._unpack_into_model(ins.parameters)

        # mirror your non-HE client: fine-tune before eval
        ft_opt = optim.Adam(self.model.parameters(), lr=LR)
        self.model.train()
        for _ in range(FINE_TUNE_EPOCHS):
            for X, y in self.train_loader:
                ft_opt.zero_grad()
                logits = self.model(X)
                loss = self.criterion(logits, y)
                loss.backward()
                ft_opt.step()

        loss, acc = evaluate_loader(self.model, self.test_loader, self.criterion)
        status = Status(code=Code.OK, message="OK")
        return EvaluateRes(status=status, loss=float(loss), num_examples=len(self.test_loader.dataset), metrics={"accuracy": float(acc)})

# ===== Main =====
if __name__ == "__main__":
    cid = sys.argv[1] if len(sys.argv) > 1 else "client_1"
    fl.client.start_client(server_address="127.0.0.1:8080", client=HEClient(cid))
