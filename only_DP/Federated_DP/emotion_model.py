# emotion_model.py (RESTORED original)
import torch
import torch.nn as nn

class EmotionNet(nn.Module):
    def __init__(self):
        super(EmotionNet, self).__init__()
        self.fc1 = nn.Linear(2, 64)     # input layer (HR, SC)
        self.relu = nn.ReLU()
        self.fc2 = nn.Linear(64, 6)     # output: 6 emotion classes

    def forward(self, x):
        x = self.fc1(x)
        x = self.relu(x)
        x = self.fc2(x)
        return x
