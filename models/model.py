import torch
import torch.nn as nn
from models.transformer import TransformerBlock
from models.config import Positional_Encoding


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
            self.tok_emb = nn.Embedding(config.vocab_size, config.hidden_size)

            # Positional Embeddings
            if config.position_encoding == Positional_Encoding.LEARNED:
                self.pos_emb = nn.Parameter(torch.zeros(1, config.max_position_embeddings, config.hidden_size))
            elif config.position_encoding == Positional_Encoding.SINUSOIDAL:
                position = torch.arange(0, config.max_position_embeddings).unsqueeze(1)
                div_term = torch.exp(torch.arange(0, config.hidden_size, 2) * (-torch.log(torch.tensor(10000.0)) / config.hidden_size))
                pos_emb = torch.zeros(config.max_position_embeddings, config.hidden_size)
                pos_emb[:, 0::2] = torch.sin(position * div_term)
                pos_emb[:, 1::2] = torch.cos(position * div_term)
                self.pos_emb = nn.Parameter(pos_emb.unsqueeze(0), requires_grad=False)
            elif config.position_encoding == "RoPE":
                self.pos_emb = nn.Parameter(torch.zeros(1, config.max_position_embeddings, config.hidden_size))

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
            end_layer = start_layer + num_stage_layers
            
            self.blocks = nn.ModuleList([TransformerBlock(config) for _ in range(num_stage_layers)])
        else:
            self.blocks = nn.ModuleList([TransformerBlock(config) for _ in range(num_layers)])

        if pp_stage is None or pp_stage == (pp_size - 1):
            self.ln_f = nn.LayerNorm(config.hidden_size)
            self.head = nn.Linear(config.hidden_size, config.vocab_size, bias=False)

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

    def forward(self, x):
        if self.tok_emb is not None:
            # We are stage 0 (expecting token indices)
            batch_size, seq_len = x.size()
            if seq_len > self.config.max_position_embeddings:
                raise ValueError("Input sequence length exceeds max_position_embeddings")

            token_embeddings = self.tok_emb(x)
            position_embeddings = self.pos_emb[:, :seq_len, :]
            x = self.drop(token_embeddings + position_embeddings)
        else:
            # We are an intermediate stage (expecting tensor activations)
            seq_len = x.size(1)

        causal_mask = torch.tril(torch.ones(seq_len, seq_len, device=x.device, dtype=torch.uint8))
        causal_mask = causal_mask.view(1, 1, seq_len, seq_len)

        for block in self.blocks:
            x = block(x, attn_mask=causal_mask)

        if self.ln_f is not None:
            x = self.ln_f(x)
            x = self.head(x)
            
        return x
