"""
Clean Accuracy vs ε Plot (Final Thesis Version)
- No gridlines or titles
- Legend placed *below* the figure (small and clean)
- Saves as high-resolution image
"""

import os
import json
import matplotlib.pyplot as plt

# ---------------- CONFIG ----------------
OUT_DIR = "dp_results"
CLIENTS = ["client_1", "client_2", "client_3"]
SAVE_PATH = os.path.join(OUT_DIR, "accuracy_vs_epsilon_final.png")

# ---------------- PLOT ----------------
plt.figure(figsize=(6, 4))

for client_id in CLIENTS:
    summary_path = os.path.join(OUT_DIR, client_id, "summary_mean_std.json")
    
    if not os.path.exists(summary_path):
        print(f"⚠️ Skipping {client_id} — no summary file found")
        continue

    with open(summary_path, "r") as f:
        data = json.load(f)

    eps = [d["epsilon"] for d in data]
    acc_mean = [d["final_test_accuracy_mean"] for d in data]

    plt.plot(
        eps,
        acc_mean,
        marker='o',
        linewidth=1.8,
        markersize=6,
        label=client_id.replace("_", " ").title()
    )

# ---------- Style Adjustments ----------
plt.xlabel("Privacy Budget (ε)", fontsize=12)
plt.ylabel("Final Test Accuracy", fontsize=12)
plt.xticks(fontsize=10)
plt.yticks(fontsize=10)
plt.grid(False)

# Legend below plot, centered, small text
plt.legend(
    frameon=False,
    fontsize=9,
    loc="upper center",
    bbox_to_anchor=(0.5, -0.15),
    ncol=3
)

plt.tight_layout(rect=[0, 0.05, 1, 1])  # leave space for legend
plt.savefig(SAVE_PATH, dpi=400, bbox_inches="tight")
plt.show()

print(f"\n✅ Saved clean final accuracy plot at: {SAVE_PATH}")
