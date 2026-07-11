import torch
import torch.nn as nn
from torch import Tensor

from inference.kv_cache import KVCache


class MultiHeadAttention(nn.Module):
    def __init__(self, config):
        super().__init__()
        self.config = config
        self.num_heads = config.num_heads
        self.head_dim = config.embed_dim // config.num_heads
        self.scale = self.head_dim ** -0.5

        self.qkv = nn.Linear(config.embed_dim, config.embed_dim * 3)
        self.out_proj = nn.Linear(config.embed_dim, config.embed_dim)
        self.attn_dropout = nn.Dropout(config.dropout)
        self.resid_dropout = nn.Dropout(config.dropout)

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
        x : Tensor
            Shape (B, T_q, E) — T_q is 1 on decode steps, full seq on prefill.
        attn_mask : Tensor or None
            Causal mask shaped (1, 1, T_q, T_kv).  Caller is responsible for
            building the correct mask given the cache offset.
        kv_cache : KVCache or None
            When provided (inference), K/V projections are accumulated in the
            cache so that each decode step processes only the new token.
        layer_idx : int or None
            Index used to address the correct slot in *kv_cache*.
            Must be provided when *kv_cache* is not None.
        """
        batch_size, seq_len, embed_dim = x.size()

        # ---- Project Q, K, V for the current input tokens ----
        qkv = self.qkv(x)
        qkv = qkv.view(batch_size, seq_len, 3, self.num_heads, self.head_dim)
        qkv = qkv.permute(2, 0, 3, 1, 4)   # (3, B, H, T_q, D)
        q, k, v = qkv[0], qkv[1], qkv[2]   # each (B, H, T_q, D)

        # ---- KV Cache: append new K/V to cached history ----
        if kv_cache is not None and layer_idx is not None:
            past = kv_cache.get(layer_idx)
            if past is not None:
                past_k, past_v = past
                k = torch.cat([past_k, k], dim=2)   # (B, H, T_past+T_q, D)
                v = torch.cat([past_v, v], dim=2)
            kv_cache.update(layer_idx, k, v)

        # ---- Scaled dot-product attention ----
        # q: (B, H, T_q, D)   k/v: (B, H, T_kv, D)
        attn_scores = torch.matmul(q, k.transpose(-2, -1)) * self.scale

        if attn_mask is not None:
            attn_scores = attn_scores.masked_fill(attn_mask == 0, float("-inf"))

        attn_probs = torch.softmax(attn_scores, dim=-1)
        attn_probs = self.attn_dropout(attn_probs)

        y = torch.matmul(attn_probs, v)                     # (B, H, T_q, D)
        y = y.transpose(1, 2).contiguous().view(batch_size, seq_len, embed_dim)
        y = self.out_proj(y)
        return self.resid_dropout(y)