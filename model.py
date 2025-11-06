import torch
import torch.nn as nn


class LoanClassifier(nn.Module):
    def __init__(self, input_dim):
        super().__init__()
        self.dropout = nn.Dropout(0.4)
        self.input_dim = input_dim
        self.network = nn.Sequential(
            nn.Linear(input_dim, 256),
            nn.BatchNorm1d(256),
            nn.ReLU(),
            self.dropout,
            nn.Linear(256, 128),
            nn.ReLU(),
            self.dropout,
            nn.Linear(128, 64),
            nn.ReLU(),
            self.dropout,
            nn.Linear(64, 1),
            nn.Sigmoid(),
        )
    def forward(self, x):
        return self.network(x)