from torch import nn
from models.config import Activation_Function

class MLP(nn.Module):
    def __init__(self, config):
        super().__init__()
        self.config = config
        activation = config.activation
        if activation == Activation_Function.RELU:
            act = nn.ReLU()
        elif activation in {Activation_Function.SILU, Activation_Function.SWISH}:
            act = nn.SiLU()
        else:
            act = nn.GELU()

        self.mlp = nn.Sequential(
            nn.Linear(config.hidden_size, config.intermediate_size),
            act,
            nn.Dropout(config.dropout),
            nn.Linear(config.intermediate_size, config.hidden_size),
            nn.Dropout(config.dropout),
        )

    def forward(self, x):
        return self.mlp(x)