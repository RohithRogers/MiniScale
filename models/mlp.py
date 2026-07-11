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
            nn.Linear(config.embed_dim, config.ffn_dim),
            act,
            nn.Dropout(config.dropout),
            nn.Linear(config.ffn_dim, config.embed_dim),
            nn.Dropout(config.dropout),
        )

    def forward(self, x):
        return self.mlp(x)