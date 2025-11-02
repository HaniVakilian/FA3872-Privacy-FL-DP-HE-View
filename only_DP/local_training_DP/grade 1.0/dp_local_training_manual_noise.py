"""
Differential Privacy Local Training (EmotionNet)
Manual Noise Multiplier Configuration (Opacus-compatible)
---------------------------------------------------------
- Sweeps ε ∈ [2, 4, 6, 8, 10]
- Manually assigns larger noise multipliers for smaller ε
- Measures accuracy, runtime, and memory per ε
- Saves trained models, results, and confusion matrices
- Demonstrates clear privacy–utility trade-off
"""

import os
import json
import time
import psutil
import torch
import torch.nn as nn
import torch.optim as optim
import torch.nn.functional as F
import pandas as pd
import numpy as np
import random
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import confusion_matrix
from torch.utils.data import DataLoader, TensorDataset
from opacus import PrivacyEngine
from emotion_model import EmotionNet


# ========= Reproducibility =========
torch.manual_seed(42)
np.random.seed(42)
random.seed(42)

# ========= Configuration =========
client_id = "client_1"
epsilons = [2, 4, 6, 8, 10]
delta = 1e-5
batch_size = 16
epochs = 10
learning_rate = 0.01
max_grad_norm = 1.0

# Manual mapping: smaller ε → larger noise
manual_noise = {
    2: 1.2,   # strong noise (high privacy)
    4: 0.8,
    6: 0.5,
    8: 0.3,
    10: 0.1   # weak noise (low privacy)
}

# ========= Paths =========
train_path = f"../../baseline/clean_data/{client_id}_train.csv"
test_path = f"../../baseline/clean_data/{client_id}_test.csv"
os.makedirs("dp_results", exist_ok=True)

# ========= Load Data =========
train_df = pd.read_csv(train_path)
test_df = pd.read_csv(test_path)

X_train = torch.tensor(train_df[["HR", "SC"]].values, dtype=torch.float32)
y_train = torch.tensor(train_df["Emo"].values, dtype=torch.long)
X_test = torch.tensor(test_df[["HR", "SC"]].values, dtype=torch.float32)
y_test = torch.tensor(test_df["Emo"].values, dtype=torch.long)

train_dataset = TensorDataset(X_train, y_train)
test_dataset = TensorDataset(X_test, y_test)

# ========= Results Storage =========
summary_results = []

# ========= Main ε Sweep =========
for target_epsilon in epsilons:
    print(f"\n===== Training with target ε = {target_epsilon} =====")

    # Model, Loss, Optimizer
    model = EmotionNet()
    criterion = nn.CrossEntropyLoss()
    optimizer = optim.SGD(model.parameters(), lr=learning_rate, momentum=0.9)

    train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True)
    test_loader = DataLoader(test_dataset, batch_size=batch_size, shuffle=False)

    # ===== Attach Privacy Engine (Manual noise multiplier) =====
    noise_mult = manual_noise[target_epsilon]
    privacy_engine = PrivacyEngine()

    model, optimizer, train_loader = privacy_engine.make_private(
        module=model,
        optimizer=optimizer,
        data_loader=train_loader,
        noise_multiplier=noise_mult,
        max_grad_norm=max_grad_norm,
    )

    print(f"→ Using manual noise_multiplier = {noise_mult} for ε = {target_epsilon}")

    # ===== Training Tracking =====
    train_acc_per_epoch, test_acc_per_epoch = [], []
    train_time_per_epoch, memory_usage_per_epoch = [], []
    process = psutil.Process(os.getpid())

    for epoch in range(epochs):
        model.train()
        correct_train, total_train = 0, 0
        total_loss = 0

        start_time = time.time()
        start_mem = process.memory_info().rss / 1024 ** 2  # MB

        for X_batch, y_batch in train_loader:
            optimizer.zero_grad()
            logits = model(X_batch)
            loss = criterion(logits, y_batch)
            loss.backward()
            optimizer.step()

            total_loss += loss.item()
            preds = torch.argmax(logits, dim=1)
            correct_train += (preds == y_batch).sum().item()
            total_train += y_batch.size(0)

        end_time = time.time()
        end_mem = process.memory_info().rss / 1024 ** 2
        epoch_time = end_time - start_time
        epoch_mem = max(0.0, end_mem - start_mem)

        train_time_per_epoch.append(epoch_time)
        memory_usage_per_epoch.append(epoch_mem)

        train_acc = correct_train / total_train
        train_acc_per_epoch.append(train_acc)

        # ---- Test ----
        model.eval()
        correct_test, total_test = 0, 0
        with torch.no_grad():
            for X_batch, y_batch in test_loader:
                logits = model(X_batch)
                preds = torch.argmax(logits, dim=1)
                correct_test += (preds == y_batch).sum().item()
                total_test += y_batch.size(0)

        test_acc = correct_test / total_test
        test_acc_per_epoch.append(test_acc)

        print(f"[ε={target_epsilon}] Epoch {epoch+1}/{epochs} | "
              f"Loss: {total_loss:.4f} | Train Acc: {train_acc:.4f} | Test Acc: {test_acc:.4f} | "
              f"Noise Mult: {noise_mult} | Time: {epoch_time:.2f}s | MemΔ: {epoch_mem:.2f}MB")

    # ===== Save model & confusion matrix =====
    model_path = f"dp_results/{client_id}_epsilon{target_epsilon}.pt"
    torch.save(model.state_dict(), model_path)

    # Confusion Matrix
    all_preds, all_labels = [], []
    model.eval()
    with torch.no_grad():
        for X_batch, y_batch in test_loader:
            logits = model(X_batch)
            preds = torch.argmax(F.softmax(logits, dim=1), dim=1)
            all_preds.extend(preds.cpu().numpy())
            all_labels.extend(y_batch.cpu().numpy())

    cm = confusion_matrix(all_labels, all_preds, labels=range(6))
    plt.figure(figsize=(6, 5))
    sns.heatmap(cm, annot=True, fmt='d', cmap='Blues')
    plt.title(f"{client_id} - DP Confusion Matrix (ε = {target_epsilon}, noise = {noise_mult})")
    plt.xlabel("Predicted")
    plt.ylabel("True")
    plt.tight_layout()
    plt.savefig(f"dp_results/{client_id}_confusion_epsilon{target_epsilon}.png", dpi=200)
    plt.close()

    # ===== Record summary =====
    final_test_acc = test_acc_per_epoch[-1]
    avg_time = np.mean(train_time_per_epoch)
    avg_mem = np.mean(memory_usage_per_epoch)

    summary_results.append({
        "epsilon": target_epsilon,
        "noise_multiplier": noise_mult,
        "final_test_accuracy": final_test_acc,
        "avg_train_time": avg_time,
        "avg_memory_MB": avg_mem
    })

# ========= Plot Summary =========
epsilons_plot = [r["epsilon"] for r in summary_results]
acc_plot = [r["final_test_accuracy"] for r in summary_results]
time_plot = [r["avg_train_time"] for r in summary_results]
mem_plot = [r["avg_memory_MB"] for r in summary_results]

plt.figure(figsize=(14, 4))

plt.subplot(1, 3, 1)
plt.plot(epsilons_plot, acc_plot, marker='o')
plt.title("Accuracy vs Epsilon")
plt.xlabel("Epsilon (ε)")
plt.ylabel("Final Test Accuracy")
plt.grid(True)

plt.subplot(1, 3, 2)
plt.plot(epsilons_plot, time_plot, marker='s', color='orange')
plt.title("Avg Training Time per Epoch")
plt.xlabel("Epsilon (ε)")
plt.ylabel("Time (s)")
plt.grid(True)

plt.subplot(1, 3, 3)
plt.plot(epsilons_plot, mem_plot, marker='^', color='red')
plt.title("Avg Memory Usage per Epoch")
plt.xlabel("Epsilon (ε)")
plt.ylabel("Memory (MB)")
plt.grid(True)

plt.tight_layout()
plt.savefig("dp_results/summary_plots_manual_noise.png", dpi=200)
plt.show()

# ========= Save Summary JSON =========
with open("dp_results/summary_results_manual_noise.json", "w") as f:
    json.dump(summary_results, f, indent=4)

print("\n✅ Differential Privacy sweep (manual noise) complete! Results saved to dp_results/")
