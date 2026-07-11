import torch
import torch.nn as nn
from torch import Tensor

from models.transformer import TransformerBlock
from models.config import Positional_Encoding
from inference.kv_cache import KVCache


class Decoder(nn.Module):
    def __init__(self, config, pp_stage=None, pp_size=None):
        super().__init__()
        self.config = config
        self.pp_stage = pp_stage
        self.pp_size = pp_size

        self.tok_emb = None
        self.pos_emb = None
        self.ln_f = None
        self.head = None

        if pp_stage is None or pp_stage == 0:
            # Token Embeddings
            self.tok_emb = nn.Embedding(config.vocab_size, config.embed_dim)

            # Positional Embeddings
            if config.position_encoding == Positional_Encoding.LEARNED:
                self.pos_emb = nn.Parameter(torch.zeros(1, config.context_window, config.embed_dim))
            elif config.position_encoding == Positional_Encoding.SINUSOIDAL:
                position = torch.arange(0, config.context_window).unsqueeze(1)
                div_term = torch.exp(torch.arange(0, config.embed_dim, 2) * (-torch.log(torch.tensor(10000.0)) / config.embed_dim))
                pos_emb = torch.zeros(config.context_window, config.embed_dim)
                pos_emb[:, 0::2] = torch.sin(position * div_term)
                pos_emb[:, 1::2] = torch.cos(position * div_term)
                self.pos_emb = nn.Parameter(pos_emb.unsqueeze(0), requires_grad=False)
            elif config.position_encoding == Positional_Encoding.ROPE:
                self.pos_emb = nn.Parameter(torch.zeros(1, config.context_window, config.embed_dim))

        self.drop = nn.Dropout(config.dropout)

        # Calculate block chunks for pipeline
        num_layers = config.num_layers
        if pp_stage is not None and pp_size is not None:
            layers_per_stage = num_layers // pp_size
            remainder = num_layers % pp_size

            start_layer = 0
            for i in range(pp_stage):
                start_layer += layers_per_stage + (1 if i < remainder else 0)

            num_stage_layers = layers_per_stage + (1 if pp_stage < remainder else 0)

            self.blocks = nn.ModuleList([TransformerBlock(config) for _ in range(num_stage_layers)])
        else:
            self.blocks = nn.ModuleList([TransformerBlock(config) for _ in range(num_layers)])

        if pp_stage is None or pp_stage == (pp_size - 1):
            self.ln_f = nn.LayerNorm(config.embed_dim)
            self.head = nn.Linear(config.embed_dim, config.vocab_size, bias=False)

        self._init_weights()

    def _init_weights(self):
        for module in self.modules():
            if isinstance(module, nn.Linear):
                nn.init.normal_(module.weight, mean=0.0, std=0.02)
                if module.bias is not None:
                    nn.init.zeros_(module.bias)
            elif isinstance(module, nn.Embedding):
                nn.init.normal_(module.weight, mean=0.0, std=0.02)

    def __repr__(self):
        return f"Decoder(config={self.config})"

    def forward(
        self,
        x: Tensor,
        kv_cache: KVCache | None = None,
        cache_offset: int = 0,
    ) -> Tensor:
        """
        Parameters
        ----------
        x : Tensor
            - Stage 0  : (B, T_q) long tensor of token IDs.
              On prefill T_q = prompt_len; on decode steps T_q = 1.
            - Other stages: (B, T_q, E) float activation tensor received
              from the previous pipeline stage.
        kv_cache : KVCache or None
            Cache instance for this stage's layers.  None during training.
        cache_offset : int
            Number of token positions already stored in the cache
            (= prompt_len on decode step 1, prompt_len+1 on step 2, …).
            Used to build the correct causal mask shape on decode steps
            where T_q=1 but attention must span T_kv = cache_offset + 1.
        """
        if self.tok_emb is not None:
            # Stage 0 — input is token indices
            batch_size, seq_len = x.size()
            if seq_len > self.config.context_window:
                raise ValueError("Input sequence length exceeds context_window")

            token_embeddings = self.tok_emb(x)
            # Positional embeddings: start from cache_offset so decode steps
            # pick up the correct position for the new token.
            position_embeddings = self.pos_emb[:, cache_offset:cache_offset + seq_len, :]
            x = self.drop(token_embeddings + position_embeddings)
        else:
            # Intermediate / last stage — input is float activations
            seq_len = x.size(1)

        # Build causal attention mask.
        # T_kv accounts for all past cached tokens plus the current query tokens.
        T_q = seq_len
        T_kv = cache_offset + seq_len
        causal_mask = torch.tril(
            torch.ones(T_kv, T_kv, device=x.device, dtype=torch.uint8)
        )
        # Slice the rows we actually need (the query positions)
        causal_mask = causal_mask[cache_offset:cache_offset + T_q, :]   # (T_q, T_kv)
        causal_mask = causal_mask.view(1, 1, T_q, T_kv)

        for layer_idx, block in enumerate(self.blocks):
            x = block(x, attn_mask=causal_mask, kv_cache=kv_cache, layer_idx=layer_idx)

        if self.ln_f is not None:
            x = self.ln_f(x)
            x = self.head(x)

        return x
