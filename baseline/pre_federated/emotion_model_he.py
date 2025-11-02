# emotion_model_he.py
# Larger EmotionNet variant for Homomorphic Encryption experiments
import torch
import torch.nn as nn
import torch.nn.functional as F

class EmotionNet_HE(nn.Module):
    def __init__(self, num_features: int = 2, num_classes: int = 5):
        super(EmotionNet_HE, self).__init__()

        # --- Larger fully connected architecture ---
        self.fc1 = nn.Linear(num_features, 128)   # previously small (2→16)
        self.fc2 = nn.Linear(128, 64)
        self.fc3 = nn.Linear(64, num_classes)

        # Optional: add dropout for stability
        self.dropout = nn.Dropout(0.3)

        # Weight initialization (helps stability for HE training)
        for m in self.modules():
            if isinstance(m, nn.Linear):
                nn.init.kaiming_uniform_(m.weight, nonlinearity='relu')
                nn.init.zeros_(m.bias)

    def forward(self, x):
        # forward pass with ReLU activations
        x = F.relu(self.fc1(x))
        x = self.dropout(F.relu(self.fc2(x)))
        x = self.fc3(x)
        return x

if __name__ == "__main__":
    model = EmotionNet_HE()
    sample = torch.rand((1, 2))
    out = model(sample)
    print("✅ EmotionNet_HE forward output:", out)
