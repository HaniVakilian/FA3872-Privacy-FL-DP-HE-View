# fl_client.py (final, organized + timestamped output)

import json, sys, os, time
import psutil
import numpy as np
import torch
import pandas as pd
from torch.utils.data import DataLoader, TensorDataset
import torch.nn as nn
import torch.optim as optim
import flwr as fl
from sklearn.metrics import confusion_matrix, classification_report
import seaborn as sns
import matplotlib

matplotlib.use("Agg")  # safe for headless systems
import matplotlib.pyplot as plt

# ====== System Setup ======
process = psutil.Process(os.getpid())
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '../pre_federated')))
from emotion_model import EmotionNet

# ====== Client Configuration ======
client_id = sys.argv[1]   # e.g. "client_1"
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

USE_DP = False  # switch True when using Opacus later
EPOCHS_PER_ROUND = 3
FINE_TUNE_EPOCHS = 2
BATCH_SIZE = 16
LR = 1e-3
WEIGHT_DECAY = 1e-5
NUM_CLASSES = 6
CLASS_NAMES = ["happy", "sad", "angry", "fear", "surprise", "disgust"]  # adjust if needed

print(f"[{client_id}] using device: {device}")

# ====== Timestamped Directories ======
timestamp = time.strftime("%Y%m%d_%H%M%S")
RESULT_DIR = f"results/{client_id}_{timestamp}"
PLOT_DIR = f"plots/{client_id}_{timestamp}"
MODEL_DIR = "models"

os.makedirs(RESULT_DIR, exist_ok=True)
os.makedirs(PLOT_DIR, exist_ok=True)
os.makedirs(MODEL_DIR, exist_ok=True)

# ====== Data Loading ======
train_df = pd.read_csv(f"../clean_data/{client_id}_train.csv")
test_df = pd.read_csv(f"../clean_data/{client_id}_test.csv")

X_train = torch.tensor(train_df[["HR", "SC"]].values, dtype=torch.float32)
y_train = torch.tensor(train_df["Emo"].values, dtype=torch.long)
X_test = torch.tensor(test_df[["HR", "SC"]].values, dtype=torch.float32)
y_test = torch.tensor(test_df["Emo"].values, dtype=torch.long)

train_loader = DataLoader(TensorDataset(X_train, y_train), batch_size=BATCH_SIZE, shuffle=True)
test_loader = DataLoader(TensorDataset(X_test, y_test), batch_size=BATCH_SIZE)

loss_fn = nn.CrossEntropyLoss()

# ====== Utility Functions ======
def peak_mem_cpu():
    return process.memory_info().rss / (1024**2)

def peak_mem_gpu():
    if torch.cuda.is_available():
        torch.cuda.synchronize()
        return torch.cuda.max_memory_allocated() / (1024**2)
    return 0.0

from sklearn.metrics import ConfusionMatrixDisplay

def plot_confusion(cm, round_idx):
    plt.figure(figsize=(6, 5))
    disp = ConfusionMatrixDisplay(confusion_matrix=cm, display_labels=CLASS_NAMES)
    disp.plot(cmap='Blues', values_format='d', ax=plt.gca(), colorbar=True)
    plt.title(f"{client_id} – Confusion Matrix (Round {round_idx})")
    plt.xlabel("Predicted label")
    plt.ylabel("True label")
    plt.tight_layout()
    out = os.path.join(PLOT_DIR, f"{client_id}_cm_round{round_idx}.png")
    plt.savefig(out, dpi=150, bbox_inches="tight")
    plt.close()
    return out



def update_accuracy_plot(logs):
    rounds = logs["round"]
    accs = logs["accuracy"]
    if not rounds or not accs:
        return
    plt.figure(figsize=(6, 4))
    plt.bar(rounds, accs, color="#4e79a7")
    plt.ylim(0, 1)
    plt.xlabel("Round")
    plt.ylabel("Accuracy")
    plt.title(f"{client_id} – Test Accuracy per Round")
    plt.tight_layout()
    out = os.path.join(PLOT_DIR, f"{client_id}_accuracy_bar.png")
    plt.savefig(out, dpi=150)
    plt.close()

# ====== FL Client Definition ======
class FlowerClient(fl.client.NumPyClient):
    def __init__(self):
        self.model = EmotionNet().to(device)
        self.optimizer = (
            optim.SGD(self.model.parameters(), lr=LR, momentum=0.9, weight_decay=WEIGHT_DECAY)
            if USE_DP
            else optim.Adam(self.model.parameters(), lr=LR, weight_decay=WEIGHT_DECAY)
        )
        self.round_counter = 0

    def get_parameters(self, config):
        return [v.cpu().numpy() for v in self.model.state_dict().values()]

    def set_parameters(self, parameters):
        state_dict = self.model.state_dict()
        for k, v in zip(state_dict.keys(), parameters):
            state_dict[k] = torch.tensor(v)
        self.model.load_state_dict(state_dict)

    def fit(self, parameters, config):
        self.set_parameters(parameters)
        self.model.train()

        if torch.cuda.is_available():
            torch.cuda.reset_peak_memory_stats()

        start = time.time()
        total_loss = 0.0
        batches = 0

        for epoch in range(EPOCHS_PER_ROUND):
            for Xb, yb in train_loader:
                Xb, yb = Xb.to(device), yb.to(device)
                self.optimizer.zero_grad()
                logits = self.model(Xb)
                loss = loss_fn(logits, yb)
                loss.backward()
                self.optimizer.step()
                total_loss += loss.item()
                batches += 1

        avg_loss = total_loss / max(1, batches)
        elapsed = time.time() - start
        cpu_mem = peak_mem_cpu()
        gpu_mem = peak_mem_gpu()
        self.round_counter += 1

        print(f"[{client_id}] ✅ Train Loss: {avg_loss:.4f} | {elapsed:.2f}s | CPU {cpu_mem:.1f}MB | GPU {gpu_mem:.1f}MB")

        log_path = os.path.join(RESULT_DIR, f"{client_id}_metrics.json")
        if os.path.exists(log_path):
            with open(log_path, "r") as f:
                logs = json.load(f)
        else:
            logs = {
                "round": [], "train_loss": [], "accuracy": [],
                "train_time": [], "train_memory_cpu": [], "train_memory_gpu": [],
                "eval_time": [], "eval_memory_cpu": [], "eval_memory_gpu": []
            }

        logs["round"].append(self.round_counter)
        logs["train_loss"].append(avg_loss)
        logs["train_time"].append(elapsed)
        logs["train_memory_cpu"].append(cpu_mem)
        logs["train_memory_gpu"].append(gpu_mem)

        with open(log_path, "w") as f:
            json.dump(logs, f, indent=2)

        return self.get_parameters(config={}), len(train_loader.dataset), {}

    def evaluate(self, parameters, config):
        self.set_parameters(parameters)

        if torch.cuda.is_available():
            torch.cuda.reset_peak_memory_stats()

        start = time.time()

        # Fine-tuning
        ft_optim = optim.Adam(self.model.parameters(), lr=LR)
        self.model.train()
        for _ in range(FINE_TUNE_EPOCHS):
            for Xb, yb in train_loader:
                Xb, yb = Xb.to(device), yb.to(device)
                ft_optim.zero_grad()
                logits = self.model(Xb)
                loss = loss_fn(logits, yb)
                loss.backward()
                ft_optim.step()

        # Evaluation
        self.model.eval()
        total_loss, correct, total = 0, 0, 0
        all_preds, all_true = [], []

        with torch.no_grad():
            for Xb, yb in test_loader:
                Xb, yb = Xb.to(device), yb.to(device)
                logits = self.model(Xb)
                loss = loss_fn(logits, yb)
                total_loss += loss.item()
                preds = torch.argmax(logits, dim=1)
                correct += (preds == yb).sum().item()
                total += yb.size(0)
                all_preds.append(preds.cpu().numpy())
                all_true.append(yb.cpu().numpy())

        acc = correct / max(1, total)
        avg_loss = total_loss / max(1, len(test_loader))
        elapsed = time.time() - start
        cpu_mem = peak_mem_cpu()
        gpu_mem = peak_mem_gpu()

        # Confusion Matrix + Report
        y_true = np.concatenate(all_true)
        y_pred = np.concatenate(all_preds)
        cm = confusion_matrix(y_true, y_pred, labels=list(range(NUM_CLASSES)))
        cm_path = plot_confusion(cm, self.round_counter)

        report = classification_report(
            y_true, y_pred, labels=list(range(NUM_CLASSES)),
            target_names=CLASS_NAMES, output_dict=True, zero_division=0
        )
        pd.DataFrame(report).transpose().to_csv(
            os.path.join(RESULT_DIR, f"{client_id}_report_round{self.round_counter}.csv")
        )

        print(f"[{client_id}] ✅ Eval Acc: {acc:.4f} | CM saved → {cm_path}")

        log_path = os.path.join(RESULT_DIR, f"{client_id}_metrics.json")
        with open(log_path, "r") as f:
            logs = json.load(f)

        logs["accuracy"].append(acc)
        logs["eval_time"].append(elapsed)
        logs["eval_memory_cpu"].append(cpu_mem)
        logs["eval_memory_gpu"].append(gpu_mem)

        with open(log_path, "w") as f:
            json.dump(logs, f, indent=2)

        update_accuracy_plot(logs)
        torch.save(self.model.state_dict(), os.path.join(MODEL_DIR, f"{client_id}_FL_round{self.round_counter}.pth"))

        return avg_loss, total, {"accuracy": acc}

# ====== Start Client ======
if __name__ == "__main__":
    fl.client.start_client(server_address="localhost:8080", client=FlowerClient().to_client())
