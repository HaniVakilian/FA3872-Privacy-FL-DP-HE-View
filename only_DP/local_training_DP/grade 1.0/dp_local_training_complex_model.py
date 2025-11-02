"""
Experiment: Effect of model complexity, batch size, and epochs
on Differential Privacy overhead (time + memory).

Changes:
- Larger model [2 → 128 → 128 → 6]
- Batch size = 64
- Epochs = 50
- GPU support enabled (measures CUDA memory)
"""

import os, time, json, random, psutil
import numpy as np
import torch, torch.nn as nn, torch.optim as optim
from torch.utils.data import DataLoader, TensorDataset
import pandas as pd
import matplotlib.pyplot as plt
from opacus import PrivacyEngine

# ========== Complex Model ==========
class EmotionNetComplex(nn.Module):
    def __init__(self):
        super().__init__()
        self.fc1 = nn.Linear(2, 128)
        self.relu1 = nn.ReLU()
        self.fc2 = nn.Linear(128, 128)
        self.relu2 = nn.ReLU()
        self.fc3 = nn.Linear(128, 6)

    def forward(self, x):
        x = self.relu1(self.fc1(x))
        x = self.relu2(self.fc2(x))
        return self.fc3(x)

# ========== Config ==========
CLIENTS = ["client_1", "client_2", "client_3"]
EPSILONS = [2, 4, 6, 8, 10]
DELTA = 1e-5
BATCH_SIZE = 64
EPOCHS = 50
LR = 0.01
MAX_GRAD_NORM = 1.0
MOMENTUM = 0.9
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
DATA_DIR = "../../baseline/clean_data"
OUT_DIR = "dp_results_complex"
os.makedirs(OUT_DIR, exist_ok=True)

def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False

# ========== Load data ==========
def load_client_data(client_id):
    train_df = pd.read_csv(os.path.join(DATA_DIR, f"{client_id}_train.csv"))
    test_df  = pd.read_csv(os.path.join(DATA_DIR, f"{client_id}_test.csv"))
    X_train = torch.tensor(train_df[["HR","SC"]].values, dtype=torch.float32)
    y_train = torch.tensor(train_df["Emo"].values, dtype=torch.long)
    X_test  = torch.tensor(test_df[["HR","SC"]].values, dtype=torch.float32)
    y_test  = torch.tensor(test_df["Emo"].values, dtype=torch.long)
    return TensorDataset(X_train, y_train), TensorDataset(X_test, y_test)

# ========== Run for each client ==========
for client_id in CLIENTS:
    print(f"\n========== Complex DP Training for {client_id} ==========")
    train_ds, test_ds = load_client_data(client_id)
    test_loader = DataLoader(test_ds, batch_size=BATCH_SIZE, shuffle=False)

    summary_results = []

    for eps in EPSILONS:
        print(f"\n--- ε = {eps} ---")
        set_seed(42 + int(eps))

        model = EmotionNetComplex().to(DEVICE)
        criterion = nn.CrossEntropyLoss()
        optimizer = optim.SGD(model.parameters(), lr=LR, momentum=MOMENTUM)

        train_loader = DataLoader(train_ds, batch_size=BATCH_SIZE, shuffle=True)
        privacy_engine = PrivacyEngine()
        model, optimizer, train_loader = privacy_engine.make_private_with_epsilon(
            module=model,
            optimizer=optimizer,
            data_loader=train_loader,
            target_epsilon=eps,
            target_delta=DELTA,
            epochs=EPOCHS,
            max_grad_norm=MAX_GRAD_NORM,
        )

        process = psutil.Process(os.getpid())
        train_time, mem_cpu, mem_gpu = [], [], []

        for epoch in range(EPOCHS):
            model.train()
            start_t = time.time()
            start_m = process.memory_info().rss / 1024**2
            if torch.cuda.is_available():
                torch.cuda.reset_peak_memory_stats()

            for xb, yb in train_loader:
                xb, yb = xb.to(DEVICE), yb.to(DEVICE)
                optimizer.zero_grad()
                loss = criterion(model(xb), yb)
                loss.backward()
                optimizer.step()

            end_t = time.time()
            end_m = process.memory_info().rss / 1024**2
            train_time.append(end_t - start_t)
            mem_cpu.append(max(0, end_m - start_m))
            if torch.cuda.is_available():
                torch.cuda.synchronize()
                mem_gpu.append(torch.cuda.max_memory_allocated() / 1024**2)
            else:
                mem_gpu.append(0)

        # Test accuracy
        model.eval()
        correct, total = 0, 0
        with torch.no_grad():
            for xb, yb in test_loader:
                xb, yb = xb.to(DEVICE), yb.to(DEVICE)
                preds = model(xb).argmax(dim=1)
                correct += (preds == yb).sum().item()
                total += yb.size(0)
        acc = correct / total

        summary_results.append({
            "epsilon": eps,
            "accuracy": acc,
            "avg_train_time": np.mean(train_time),
            "avg_cpu_mem_MB": np.mean(mem_cpu),
            "avg_gpu_mem_MB": np.mean(mem_gpu),
        })
        print(f"ε={eps}: acc={acc:.4f}, time≈{np.mean(train_time):.3f}s, "
              f"CPUΔ≈{np.mean(mem_cpu):.2f}MB, GPU≈{np.mean(mem_gpu):.2f}MB")

    # Save and plot
    os.makedirs(f"{OUT_DIR}/{client_id}", exist_ok=True)
    with open(f"{OUT_DIR}/{client_id}/complex_summary.json","w") as f:
        json.dump(summary_results, f, indent=2)

    eps_vals = [x["epsilon"] for x in summary_results]
    acc_vals = [x["accuracy"] for x in summary_results]
    time_vals = [x["avg_train_time"] for x in summary_results]
    cpu_vals = [x["avg_cpu_mem_MB"] for x in summary_results]
    gpu_vals = [x["avg_gpu_mem_MB"] for x in summary_results]

    plt.figure(figsize=(14,4))
    plt.subplot(1,4,1); plt.plot(eps_vals, acc_vals, '-o'); plt.title("Accuracy vs ε"); plt.grid(True)
    plt.subplot(1,4,2); plt.plot(eps_vals, time_vals, '-s', color='orange'); plt.title("Avg Time/epoch"); plt.grid(True)
    plt.subplot(1,4,3); plt.plot(eps_vals, cpu_vals, '-^', color='red'); plt.title("CPU Memory Δ/epoch"); plt.grid(True)
    plt.subplot(1,4,4); plt.plot(eps_vals, gpu_vals, '-d', color='green'); plt.title("GPU Memory/epoch"); plt.grid(True)
    plt.tight_layout()
    plt.savefig(f"{OUT_DIR}/{client_id}/complex_plots.png", dpi=200)
    plt.show()

print("\n✅ Complex DP experiment finished.")
