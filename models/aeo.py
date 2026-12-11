
import torch
import torch.nn as nn


class AEO(nn.Module):
    def __init__(self, input_dim: int, hidden_dim: int):
        super().__init__()

        self.encoder = nn.Sequential(
            nn.Linear(input_dim, hidden_dim, bias=False),
            nn.Tanh(),
            nn.Linear(hidden_dim, input_dim, bias=False)
        )

        self.decoder = nn.Sequential(
            nn.Linear(input_dim, hidden_dim, bias=False),
            nn.Tanh(),
            nn.Linear(hidden_dim, input_dim, bias=False)
        )

    def encode(self, x):
        y = self.encoder(x)
        return y

    def decode(self, y):
        x_hat = self.decoder(y)
        return x_hat

    def forward(self, x):
        y = self.encode(x)
        x_hat = self.decode(y)
        return x_hat
