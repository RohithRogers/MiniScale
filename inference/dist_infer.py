"""
inference/dist_infer.py

Distributed Pipeline-Parallel Inference — clean two-stage architecture.

Stage 1 — Node lifecycle  : spawn_inference_nodes()
    Spawns one OS process per pipeline stage (pp_size processes total).
    Each process constructs an InferenceNode (Communicator + model shard +
    KVCache) and then calls run_distributed_inference().

Stage 2 — Pure inference  : run_distributed_inference()
    Accepts a fully-constructed InferenceNode and generation config.
    Runs the prefill + autoregressive decode loop across the PP pipeline.
    No I/O, no process management, no checkpoint loading — pure forward passes.

Pipeline layout (PP-only, no DP):
    rank 0  →  rank 1  →  …  →  rank pp_size-1
    (embed)   (blocks)         (blocks + LM-head + sampler)

Token flow per decode step:
    rank 0 sends activation → … → last rank samples token → sends token_id → rank 0
"""

from __future__ import annotations

import os
import multiprocessing as mp
from dataclasses import dataclass

import torch
from tokenizers import Tokenizer

from communication.communicator import Communicator
from inference.inference_config import InferenceConfig
from inference.kv_cache import KVCache
from models.config import (
    ModelConfig,
    Positional_Encoding,
    Activation_Function,
    Attention_Type,
    Normalization_Type,
)
from models.model import Decoder

device = "cuda" if torch.cuda.is_available() else "cpu"


# ---------------------------------------------------------------------------
# InferenceNode — everything a single pipeline rank needs
# ---------------------------------------------------------------------------

@dataclass
class InferenceNode:
    """
    All state for one pipeline rank, constructed inside the worker process.

    Attributes
    ----------
    rank        : Global rank of this process (== pp_rank since no DP).
    pp_rank     : Stage index in the pipeline (0 = first, pp_size-1 = last).
    pp_size     : Total number of pipeline stages.
    pp_prev     : Rank of the previous stage, or None for the first stage.
    pp_next     : Rank of the next stage, or None for the last stage.
    comm        : Communicator mesh (socket-based point-to-point).
    model       : Decoder shard for this PP stage, loaded and in eval mode.
    config      : ModelConfig shared across all stages.
    kv_cache    : KVCache instance for this stage's transformer layers.
    device      : "cuda" or "cpu".
    """
    rank:     int
    pp_rank:  int
    pp_size:  int
    pp_prev:  int | None
    pp_next:  int | None
    comm:     Communicator
    model:    Decoder
    config:   ModelConfig
    kv_cache: KVCache
    device:   str


# ---------------------------------------------------------------------------
# Internal worker — runs inside each spawned process
# ---------------------------------------------------------------------------

def _node_worker(
    rank: int,
    pp_size: int,
    checkpoint_dir: str,
    prompt: str,
    tokenizer_file: str,
    infer_cfg: InferenceConfig,
) -> None:
    """
    Entry point for each mp.Process.

    1. Builds the Communicator (implicit all-ready barrier — every rank
       blocks here until all socket connections are established).
    2. Loads the tokenizer and builds ModelConfig.
    3. Instantiates the Decoder shard for this PP stage and loads its
       checkpoint.
    4. Creates a KVCache for this stage's layers.
    5. Calls run_distributed_inference() with the fully wired node.
    """
    print(f"[Rank {rank}] Worker starting (PP stage {rank}/{pp_size - 1})...")

    # 1. Communication mesh — all ranks must reach this point before any
    #    inference work begins (sockets establish connections to every peer).
    comm = Communicator(rank, world_size=pp_size)

    # 2. Pipeline neighbour ranks
    pp_prev = rank - 1 if rank > 0 else None
    pp_next = rank + 1 if rank < pp_size - 1 else None

    print(f"[Rank {rank}] PP prev={pp_prev}, PP next={pp_next}")

    # 3. Tokenizer + model config
    tokenizer = Tokenizer.from_file(tokenizer_file)
    config = ModelConfig(
        vocab_size=tokenizer.get_vocab_size(),
        embed_dim=1024,
        num_heads=8,
        num_layers=6,
        ffn_dim=256,
        context_window=512,
        position_encoding=Positional_Encoding.LEARNED,
        attention_type=Attention_Type.SELF_ATTENTION,
        norm_type=Normalization_Type.LAYER_NORM,
        activation=Activation_Function.GELU,
        dropout=0.1,
    )

    # 4. Model shard for this stage
    model = Decoder(config, pp_stage=rank, pp_size=pp_size).to(device)

    checkpoint_path = os.path.join(checkpoint_dir, f"checkpoint_pp{rank}_epoch1.pt")
    if os.path.exists(checkpoint_path):
        print(f"[Rank {rank}] Loading checkpoint: {checkpoint_path}")
        state = torch.load(checkpoint_path, map_location=device, weights_only=False)
        model.load_state_dict(state.get("model_state_dict", state))
    else:
        print(f"[Rank {rank}] Warning: checkpoint not found at {checkpoint_path!r}. "
              "Using random weights.")

    model.eval()

    # 5. KV cache — one slot per layer this stage owns
    num_stage_layers = len(model.blocks)
    kv_cache = KVCache(num_layers=num_stage_layers, device=device)

    # 6. Assemble the node and run inference
    node = InferenceNode(
        rank=rank,
        pp_rank=rank,
        pp_size=pp_size,
        pp_prev=pp_prev,
        pp_next=pp_next,
        comm=comm,
        model=model,
        config=config,
        kv_cache=kv_cache,
        device=device,
    )

    run_distributed_inference(node, prompt, tokenizer, infer_cfg)

    comm.backend.close()


# ---------------------------------------------------------------------------
# spawn_inference_nodes — ONLY spawns; nothing else
# ---------------------------------------------------------------------------

def spawn_inference_nodes(
    pp_size: int = 2,
    checkpoint_dir: str = "checkpoints",
    prompt: str = "Hello",
    tokenizer_file: str = "custom_tokenizer.json",
    infer_cfg: InferenceConfig | None = None,
) -> None:
    """
    Spawn one process per pipeline stage and wait for all to complete.

    This function is intentionally minimal: it computes ranks, launches
    processes, and joins them.  All node construction and inference logic
    lives in _node_worker / run_distributed_inference.

    Parameters
    ----------
    pp_size        : Number of pipeline stages (= total processes).
    checkpoint_dir : Directory containing per-stage checkpoint files.
    prompt         : Text prompt to feed into the model.
    tokenizer_file : Path to the HuggingFace tokenizer JSON file.
    infer_cfg      : Generation hyperparameters (uses defaults if None).
    """
    if infer_cfg is None:
        infer_cfg = InferenceConfig()

    print(
        f"Spawning {pp_size} pipeline stage(s) for distributed inference...\n"
        f"  max_new_tokens={infer_cfg.max_new_tokens}, "
        f"temperature={infer_cfg.temperature}, "
        f"top_k={infer_cfg.top_k}, top_p={infer_cfg.top_p}, "
        f"kv_cache={infer_cfg.use_kv_cache}"
    )

    processes: list[mp.Process] = []
    for rank in range(pp_size):
        p = mp.Process(
            target=_node_worker,
            args=(rank, pp_size, checkpoint_dir, prompt, tokenizer_file, infer_cfg),
        )
        p.start()
        processes.append(p)

    for p in processes:
        p.join()

    print("Distributed inference complete.")


# ---------------------------------------------------------------------------
# run_distributed_inference — pure inference, no spawning
# ---------------------------------------------------------------------------

def _sample_next_token(
    logits: torch.Tensor,
    cfg: InferenceConfig,
) -> int:
    """
    Apply temperature / top-k / top-p and sample one token ID.

    Parameters
    ----------
    logits : (1, vocab_size) raw logit tensor from the last stage.
    cfg    : InferenceConfig holding sampling hyperparameters.

    Returns
    -------
    Sampled token ID as a Python int.
    """
    logits = logits[:, -1, :]   # (1, vocab_size) — take the last position

    # Greedy shortcut
    if cfg.temperature == 0.0:
        return logits.argmax(dim=-1).item()

    # Temperature scaling
    if cfg.temperature != 1.0:
        logits = logits / cfg.temperature

    # Top-K filtering
    if cfg.top_k is not None and cfg.top_k > 0:
        k = min(cfg.top_k, logits.size(-1))
        top_k_vals, _ = torch.topk(logits, k, dim=-1)
        threshold = top_k_vals[:, -1].unsqueeze(-1)
        logits = logits.masked_fill(logits < threshold, float("-inf"))

    # Top-P (nucleus) filtering
    if cfg.top_p is not None and 0.0 < cfg.top_p < 1.0:
        sorted_logits, sorted_indices = torch.sort(logits, dim=-1, descending=True)
        cumulative_probs = torch.cumsum(torch.softmax(sorted_logits, dim=-1), dim=-1)
        # Remove tokens whose cumulative probability exceeds top_p
        sorted_logits[cumulative_probs - torch.softmax(sorted_logits, dim=-1) > cfg.top_p] = float("-inf")
        logits = torch.zeros_like(logits).scatter_(-1, sorted_indices, sorted_logits)

    probs = torch.softmax(logits, dim=-1)
    return torch.multinomial(probs, num_samples=1).item()


def run_distributed_inference(
    node: InferenceNode,
    prompt: str,
    tokenizer: Tokenizer,
    cfg: InferenceConfig,
) -> list[int] | None:
    """
    Autoregressive token generation across the PP pipeline.

    Returned value is the list of *all* token IDs (prompt + generated)
    on rank 0 only.  All other ranks return None.

    Two-phase generation
    --------------------
    Prefill (t = 0)
        Stage 0 embeds the full prompt sequence and sends activations forward.
        Every subsequent stage processes the full activation sequence.
        The KV cache is populated across all stages.

    Decode (t = 1 … max_new_tokens)
        Stage 0 embeds only the single new token (T_q = 1).
        Each stage processes just that one-token activation — O(1) per step
        instead of O(T) — because the attention history lives in the cache.
        The last stage samples the next token and sends its ID back to rank 0.

    Communication pattern
    ---------------------
        rank 0  ──act──►  rank 1  ──act──►  …  ──act──►  rank N
        rank 0  ◄──tok──────────────────────────────────  rank N
    """
    node.model.eval()
    node.kv_cache.clear()

    last_rank = node.pp_size - 1
    generated_ids: list[int] = []
    cache_offset: int = 0

    with torch.no_grad():

        # ------------------------------------------------------------------
        # STAGE 0 — first pipeline stage
        # ------------------------------------------------------------------
        if node.pp_rank == 0:
            encoded = tokenizer.encode(prompt)
            input_ids = torch.tensor(encoded.ids, dtype=torch.long,
                                     device=node.device).unsqueeze(0)  # (1, L)
            generated_ids = list(encoded.ids)

            # ---- Prefill ----
            act = node.model(
                input_ids,
                kv_cache=node.kv_cache if cfg.use_kv_cache else None,
                cache_offset=0,
            )
            cache_offset = input_ids.size(1)        # = prompt length
            if node.pp_next is not None:
                node.comm.send(act.cpu(), node.pp_next)

            # Wait for the first sampled token from the last stage
            next_token_id: int = node.comm.recv(last_rank)
            generated_ids.append(next_token_id)

            # ---- Decode loop ----
            for _ in range(cfg.max_new_tokens - 1):
                new_token = torch.tensor(
                    [[next_token_id]], dtype=torch.long, device=node.device
                )  # (1, 1)

                act = node.model(
                    new_token,
                    kv_cache=node.kv_cache if cfg.use_kv_cache else None,
                    cache_offset=cache_offset,
                )
                cache_offset += 1

                if node.pp_next is not None:
                    node.comm.send(act.cpu(), node.pp_next)

                next_token_id = node.comm.recv(last_rank)
                generated_ids.append(next_token_id)

            # Print result
            output_text = tokenizer.decode(generated_ids)
            print(f"\n{'=' * 42}")
            print(f"[PP Rank 0] Generated output:")
            print(output_text)
            print(f"{'=' * 42}\n")

            return generated_ids

        # ------------------------------------------------------------------
        # INTERMEDIATE STAGES — pass activations forward, no sampling
        # ------------------------------------------------------------------
        elif node.pp_rank < last_rank:
            # Prefill
            act = node.comm.recv(node.pp_prev).to(node.device)
            act = node.model(
                act,
                kv_cache=node.kv_cache if cfg.use_kv_cache else None,
                cache_offset=0,
            )
            if node.pp_next is not None:
                node.comm.send(act.cpu(), node.pp_next)

            # Decode loop — receive 1-token activation each step
            for _ in range(cfg.max_new_tokens):
                act = node.comm.recv(node.pp_prev).to(node.device)
                # cache_offset = how many tokens the cache already holds
                offset = node.kv_cache.seq_len if cfg.use_kv_cache else 0
                act = node.model(
                    act,
                    kv_cache=node.kv_cache if cfg.use_kv_cache else None,
                    cache_offset=offset,
                )
                if node.pp_next is not None:
                    node.comm.send(act.cpu(), node.pp_next)

            return None

        # ------------------------------------------------------------------
        # LAST STAGE — samples the next token and sends it back to rank 0
        # ------------------------------------------------------------------
        else:  # node.pp_rank == last_rank
            # Prefill
            act = node.comm.recv(node.pp_prev).to(node.device)
            logits = node.model(
                act,
                kv_cache=node.kv_cache if cfg.use_kv_cache else None,
                cache_offset=0,
            )
            next_token_id = _sample_next_token(logits, cfg)
            node.comm.send(next_token_id, dst=0)

            # Decode loop
            for _ in range(cfg.max_new_tokens - 1):
                act = node.comm.recv(node.pp_prev).to(node.device)
                offset = node.kv_cache.seq_len if cfg.use_kv_cache else 0
                logits = node.model(
                    act,
                    kv_cache=node.kv_cache if cfg.use_kv_cache else None,
                    cache_offset=offset,
                )
                next_token_id = _sample_next_token(logits, cfg)
                node.comm.send(next_token_id, dst=0)

            return None


# ---------------------------------------------------------------------------
# CLI entry point
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description="Distributed Pipeline-Parallel Inference")
    parser.add_argument("--pp_size",       type=int,   default=2,
                        help="Number of pipeline stages")
    parser.add_argument("--checkpoint_dir",type=str,   default="checkpoints",
                        help="Directory of per-stage checkpoint files")
    parser.add_argument("--prompt",        type=str,   default="Hello how are you",
                        help="Inference starting prompt")
    parser.add_argument("--max_tokens",    type=int,   default=15,
                        help="Number of new tokens to generate")
    parser.add_argument("--temp",          type=float, default=1.0,
                        help="Sampling temperature (0 = greedy)")
    parser.add_argument("--top_k",         type=int,   default=None,
                        help="Top-K sampling (disabled by default)")
    parser.add_argument("--top_p",         type=float, default=None,
                        help="Nucleus (top-p) sampling (disabled by default)")
    parser.add_argument("--no_kv_cache",   action="store_true",
                        help="Disable KV cache (for debugging)")
    parser.add_argument("--tokenizer",     type=str,   default="custom_tokenizer.json",
                        help="Path to tokenizer file")
    args = parser.parse_args()

    cfg = InferenceConfig(
        max_new_tokens=args.max_tokens,
        temperature=args.temp,
        top_k=args.top_k,
        top_p=args.top_p,
        use_kv_cache=not args.no_kv_cache,
    )

    spawn_inference_nodes(
        pp_size=args.pp_size,
        checkpoint_dir=args.checkpoint_dir,
        prompt=args.prompt,
        tokenizer_file=args.tokenizer,
        infer_cfg=cfg,
    )
