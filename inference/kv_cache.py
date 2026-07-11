"""
inference/kv_cache.py

Key-Value Cache for autoregressive decoding.

During the prefill pass (t=0, full prompt), each layer populates the cache
with K and V projections for every prompt token.  On every subsequent decode
step only the *new* token's K/V projections are computed and appended, so
attention is O(1) in compute rather than O(T²) per step.

Each PP stage manages a cache for its own subset of layers only.
"""

from __future__ import annotations

import torch
from torch import Tensor


class KVCache:
    """
    Stores past Key and Value tensors for each transformer layer.

    Tensors are shaped:
        (batch_size, num_heads, seq_so_far, head_dim)

    Usage
    -----
    cache = KVCache(num_layers=3, device="cpu")

    # inside attention forward — prefill
    cache.update(layer_idx=0, new_k=k, new_v=v)

    # inside attention forward — decode step
    past_k, past_v = cache.get(layer_idx=0)          # shape (B, H, T_past, D)
    k = torch.cat([past_k, new_k], dim=2)            # (B, H, T_past+1, D)
    v = torch.cat([past_v, new_v], dim=2)
    cache.update(layer_idx=0, new_k=k, new_v=v)      # store concatenated
    """

    def __init__(self, num_layers: int, device: str = "cpu") -> None:
        self.num_layers = num_layers
        self.device = device
        # layer_idx -> (K, V)
        self._store: dict[int, tuple[Tensor, Tensor]] = {}

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    def get(self, layer_idx: int) -> tuple[Tensor, Tensor] | None:
        """Return cached (K, V) for *layer_idx*, or None on first call."""
        return self._store.get(layer_idx, None)

    def update(self, layer_idx: int, new_k: Tensor, new_v: Tensor) -> None:
        """Replace the stored (K, V) for *layer_idx* with *new_k* / *new_v*."""
        self._store[layer_idx] = (new_k, new_v)

    def clear(self) -> None:
        """Reset cache — call at the start of each new generation request."""
        self._store.clear()

    @property
    def seq_len(self) -> int:
        """Number of token positions currently stored (0 if empty)."""
        if not self._store:
            return 0
        k, _ = next(iter(self._store.values()))
        return k.size(2)   # (B, H, T, D)

    def __repr__(self) -> str:  # pragma: no cover
        return (
            f"KVCache(num_layers={self.num_layers}, "
            f"seq_len={self.seq_len}, device={self.device!r})"
        )
