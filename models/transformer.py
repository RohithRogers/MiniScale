import torch.nn as nn
from torch import Tensor

from models.attention import MultiHeadAttention
from models.mlp import MLP
from models.config import Normalization_Type
from inference.kv_cache import KVCache


class TransformerBlock(nn.Module):
    def __init__(self, config):
        super().__init__()
        self.config = config
        self.attn = MultiHeadAttention(config)
        self.mlp = MLP(config)

        if config.norm_type == Normalization_Type.BATCH_NORM:
            self.ln1 = nn.BatchNorm1d(config.embed_dim)
            self.ln2 = nn.BatchNorm1d(config.embed_dim)
            self.use_batchnorm = True
        else:
            self.ln1 = nn.LayerNorm(config.embed_dim)
            self.ln2 = nn.LayerNorm(config.embed_dim)
            self.use_batchnorm = False

    def forward(
        self,
        x: Tensor,
        attn_mask: Tensor | None = None,
        kv_cache: KVCache | None = None,
        layer_idx: int | None = None,
    ) -> Tensor:
        """
        Parameters
        ----------
        x         : (B, T_q, E)
        attn_mask : (1, 1, T_q, T_kv) causal mask
        kv_cache  : KVCache instance for this PP stage (inference only)
        layer_idx : position of this block in the PP stage's local layer list
        """
        residual = x

        # Pre-norm
        if self.use_batchnorm:
            x = x.transpose(1, 2)
            x = self.ln1(x).transpose(1, 2)
        else:
            x = self.ln1(x)

        # Self-attention (with optional KV caching)
        x = residual + self.attn(x, attn_mask=attn_mask,
                                 kv_cache=kv_cache, layer_idx=layer_idx)
        residual = x

        # Pre-norm for MLP
        if self.use_batchnorm:
            x = x.transpose(1, 2)
            x = self.ln2(x).transpose(1, 2)
        else:
            x = self.ln2(x)

        x = residual + self.mlp(x)
        return x
