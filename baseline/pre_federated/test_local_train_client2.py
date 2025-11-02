import json
import pandas as pd
import torch
import torch.nn as nn
import torch.optim as optim
from sklearn.metrics import accuracy_score, confusion_matrix, ConfusionMatrixDisplay
from torch.utils.data import DataLoader, TensorDataset
import matplotlib.pyplot as plt
import torch.nn.functional as F
import time
import psutil
import os
from emotion_model import EmotionNet
import numpy as np
from sklearn.metrics import confusion_matrix, ConfusionMatrixDisplay

process = psutil.Process(os.getpid())

# ======== Load preprocessed client data ========
client_id = "client_2"
train_path = f"../clean_data/{client_id}_train.csv"
test_path = f"../clean_data/{client_id}_test.csv"

train_df = pd.read_csv(train_path)
test_df = pd.read_csv(test_path)

X_train = torch.tensor(train_df[["HR", "SC"]].values, dtype=torch.float32)
y_train = torch.tensor(train_df["Emo"].values, dtype=torch.long)
X_test = torch.tensor(test_df[["HR", "SC"]].values, dtype=torch.float32)
y_test = torch.tensor(test_df["Emo"].values, dtype=torch.long)

train_loader = DataLoader(TensorDataset(X_train, y_train), batch_size=16, shuffle=True)
test_loader = DataLoader(TensorDataset(X_test, y_test), batch_size=16)

# ======== Model, Loss, Optimizer ========
model = EmotionNet()

# --- Class-weighted loss to handle imbalance ---
num_classes = 6
class_counts = torch.bincount(y_train, minlength=num_classes).float()
weights = (class_counts.sum() / (num_classes * class_counts)).clamp(min=1e-6)
criterion = nn.CrossEntropyLoss(weight=weights)

optimizer = optim.Adam(model.parameters(), lr=0.001)

# ======== Training Loop with Accuracy Tracking ========
EPOCHS = 10
train_acc_per_epoch = []
test_acc_per_epoch = []

log_data = {
    "epoch": [],
    "train_acc": [],
    "test_acc": [],
    "train_time": [],      # 🚀 Added
    "train_memory": [],    # 🚀 Added
    "eval_time": [],       # 🚀 Added
    "eval_memory": []      # 🚀 Added
}
print("Class counts:", class_counts.tolist())
print("Weights used:", weights.tolist())


for epoch in range(EPOCHS):
    model.train()
    correct_train, total_train = 0, 0
    total_loss = 0

    # 🚀 Track time + memory before training
    start_time = time.time()
    mem_before = process.memory_info().rss / (1024 ** 2)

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

    train_acc = correct_train / total_train
    train_acc_per_epoch.append(train_acc)

    # 🚀 Time + memory after training
    end_time = time.time()
    mem_after = process.memory_info().rss / (1024 ** 2)
    train_time = end_time - start_time
    peak_mem = max(mem_before, mem_after)

    # ===== Evaluate on test set =====
    model.eval()
    correct_test = 0
    total_test = 0

    eval_start = time.time()
    eval_mem_before = process.memory_info().rss / (1024 ** 2)

    with torch.no_grad():
        for X_batch, y_batch in test_loader:
            logits = model(X_batch)
            preds = torch.argmax(logits, dim=1)
            correct_test += (preds == y_batch).sum().item()
            total_test += y_batch.size(0)

    eval_end = time.time()
    eval_mem_after = process.memory_info().rss / (1024 ** 2)

    test_acc = correct_test / total_test
    test_acc_per_epoch.append(test_acc)

    # 🚀 Log times and memory
    log_data["epoch"].append(epoch + 1)
    log_data["train_acc"].append(train_acc)
    log_data["test_acc"].append(test_acc)
    log_data["train_time"].append(train_time)
    log_data["train_memory"].append(peak_mem)
    log_data["eval_time"].append(eval_end - eval_start)
    log_data["eval_memory"].append(max(eval_mem_before, eval_mem_after))

    print(f"[Epoch {epoch+1}] Loss: {total_loss:.4f} | "
          f"Train Acc: {train_acc:.4f} | Test Acc: {test_acc:.4f} | "
          f"Time: {train_time:.2f}s | Mem: {peak_mem:.2f} MB")

# ======== Final Test Accuracy ========
print(f"\n[Client: {client_id}] Final Test Accuracy: {test_acc:.4f}")

# ======== Save Accuracy Logs ========
os.makedirs("results", exist_ok=True)
client_log_file = f"results/{client_id}_local.json"
with open(client_log_file, "w") as f:
    json.dump(log_data, f)

print(f"[{client_id}] Accuracy + resource log saved to: {client_log_file}")

# ======== Plot Accuracies ========
plt.plot(range(1, EPOCHS+1), train_acc_per_epoch, label="Train Accuracy")
plt.plot(range(1, EPOCHS+1), test_acc_per_epoch, label="Test Accuracy")
plt.xlabel("Epoch")
plt.ylabel("Accuracy")
plt.title(f"Client {client_id} - Local Training Accuracy")
plt.legend()
plt.grid(True)
plt.show()

# ======== Confusion Matrix ========
all_preds = []
all_labels = []

with torch.no_grad():
    for X_batch, y_batch in test_loader:
        logits = model(X_batch)
        preds = torch.argmax(F.softmax(logits, dim=1), dim=1)
        all_preds.extend(preds.cpu().numpy())
        all_labels.extend(y_batch.cpu().numpy())

# Define all emotion labels explicitly (0–5)
emotion_labels = [0, 1, 2, 3, 4, 5]
emotion_names = ["happy", "sad", "angry", "fear", "surprise", "disgust"]

# Create confusion matrix with all labels included
cm = confusion_matrix(all_labels, all_preds, labels=emotion_labels, normalize=None)

# ======== Save confusion matrix to CSV ========
os.makedirs("results", exist_ok=True)
np.savetxt(f"results/{client_id}_confusion_matrix.csv", cm, fmt='%d', delimiter=",")

# ======== Plot Confusion Matrix ========
plt.figure(figsize=(10, 8))  # make it visually large
disp = ConfusionMatrixDisplay(confusion_matrix=cm, display_labels=emotion_names)
disp.plot(cmap='Blues', values_format='d', ax=plt.gca())
plt.title(f"Client {client_id} - Confusion Matrix (Local)")
plt.show()

# ======== Class-wise Accuracy ========
print("\nClass-wise Accuracy:")
class_acc = cm.diagonal() / cm.sum(axis=1)
for name, acc in zip(emotion_names, class_acc):
    print(f"{name}: {acc:.2f}")

# ======== Evaluate on professor's normalized test.csv ========
global_test_path = "../clean_data/test.csv"  # make sure this is the normalized file

if os.path.exists(global_test_path):
    print(f"\n[External Global Test Evaluation for {client_id}]")
    global_df = pd.read_csv(global_test_path)

    # Check expected normalized columns
    if set(["HR", "SC", "Emo"]).issubset(global_df.columns):
        X_global = torch.tensor(global_df[["HR", "SC"]].values, dtype=torch.float32)
        y_global = torch.tensor(global_df["Emo"].values, dtype=torch.long)

        # Evaluate model on the global test dataset
        model.eval()
        with torch.no_grad():
            logits = model(X_global)
            preds = torch.argmax(F.softmax(logits, dim=1), dim=1)

        # Compute accuracy
        global_acc = (preds == y_global).sum().item() / len(y_global)
        print(f"External Test Accuracy (Professor's Normalized test.csv): {global_acc:.4f}")

        # Compute confusion matrix
        emotion_labels = [0, 1, 2, 3, 4, 5]
        emotion_names = ["happy", "sad", "angry", "fear", "surprise", "disgust"]
        cm_global = confusion_matrix(y_global, preds, labels=emotion_labels)

        # Save confusion matrix
        os.makedirs("results", exist_ok=True)
        np.savetxt(f"results/{client_id}_external_confusion_matrix.csv", cm_global, fmt='%d', delimiter=",")

        # Plot confusion matrix
        plt.figure(figsize=(10, 8))
        disp = ConfusionMatrixDisplay(confusion_matrix=cm_global, display_labels=emotion_names)
        disp.plot(cmap='Blues', values_format='d', ax=plt.gca())
        plt.title(f"{client_id} - External Global Test Confusion Matrix (Professor's Dataset)")
        plt.show()

        # Print class-wise accuracy
        print("\nClass-wise Accuracy (External Global Test):")
        class_acc_global = cm_global.diagonal() / cm_global.sum(axis=1)
        for name, acc in zip(emotion_names, class_acc_global):
            print(f"{name}: {acc:.2f}")
    else:
        print("⚠️ The test.csv file does not contain the expected columns: HR, SC, Emo")
else:
    print("⚠️ No external test.csv file found.")

