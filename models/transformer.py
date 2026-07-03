import torch.nn as nn
from models.attention import MultiHeadAttention
from models.mlp import MLP
from models.config import Normalization_Type


class TransformerBlock(nn.Module):
    def __init__(self, config):
        super().__init__()
        self.config = config
        self.attn = MultiHeadAttention(config)
        self.mlp = MLP(config)

        if config.norm_type == Normalization_Type.BATCH_NORM:
            self.ln1 = nn.BatchNorm1d(config.hidden_size)
            self.ln2 = nn.BatchNorm1d(config.hidden_size)
            self.use_batchnorm = True
        else:
            self.ln1 = nn.LayerNorm(config.hidden_size)
            self.ln2 = nn.LayerNorm(config.hidden_size)
            self.use_batchnorm = False

    def forward(self, x, attn_mask=None):
        residual = x
        if self.use_batchnorm:
            x = x.transpose(1, 2)
            x = self.ln1(x).transpose(1, 2)
        else:
            x = self.ln1(x)

        x = residual + self.attn(x, attn_mask=attn_mask)
        residual = x

        if self.use_batchnorm:
            x = x.transpose(1, 2)
            x = self.ln2(x).transpose(1, 2)
        else:
            x = self.ln2(x)

        x = residual + self.mlp(x)
        return x
