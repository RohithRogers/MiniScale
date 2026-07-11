"""
inference/inference_config.py

Configuration dataclass for inference-time generation hyperparameters.
Keeps all tuning knobs in one place and out of the core generation loop.
"""

from __future__ import annotations

from dataclasses import dataclass, field


@dataclass
class InferenceConfig:
    """
    Hyperparameters that control the autoregressive generation loop.

    Attributes
    ----------
    max_new_tokens : int
        Maximum number of tokens to generate beyond the prompt.
    temperature : float
        Scales logits before softmax.  Use 1.0 for no scaling, values < 1.0
        make the distribution sharper (more deterministic), > 1.0 makes it
        flatter (more random).  Set to 0.0 to use greedy (argmax) decoding.
    top_k : int or None
        If set, only the *top_k* highest-probability tokens are kept before
        sampling.  Disabled when None.
    top_p : float or None
        Nucleus sampling threshold.  Tokens are sorted by descending
        probability; we keep the smallest set whose cumulative probability
        exceeds *top_p*.  Disabled when None.
    use_kv_cache : bool
        When True (default) the KV cache is used so each decode step only
        processes a single new token.  Set False only for debugging/testing
        to compare outputs against the naive full-sequence forward pass.
    """

    max_new_tokens: int = 20
    temperature: float = 1.0
    top_k: int | None = None
    top_p: float | None = None
    use_kv_cache: bool = True
