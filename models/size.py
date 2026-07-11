from models.config import Positional_Encoding, Normalization_Type

def estimate_model_size(
    vocab_size=50000,
    embed_dim=1024,
    num_heads=8,
    num_layers=6,
    ffn_dim=256,
    context_window=512,
    position_encoding=Positional_Encoding.LEARNED, # "learned", "sinusoidal", or "RoPE"
    norm_type=Normalization_Type.LAYER_NORM
):
    """
    Estimates the number of parameters and memory size of the Decoder model.
    """
    
    # 1. Embeddings
    tok_emb_params = vocab_size * embed_dim
    
    # Position Embedding (Learned/RoPE are parameters; Sinusoidal is static and requires_grad=False)
    if position_encoding in [Positional_Encoding.LEARNED, Positional_Encoding.ROPE]:
        pos_emb_params = context_window * embed_dim
    else:
        pos_emb_params = 0
        
    embeddings_total = tok_emb_params + pos_emb_params

    # 2. Transformer Block (Calculated per block, then multiplied by num_layers)
    # MultiHeadAttention:
    # - qkv projection weight: 3 * embed_dim * embed_dim
    # - qkv projection bias: 3 * embed_dim
    # - out_proj weight: embed_dim * embed_dim
    # - out_proj bias: embed_dim
    qkv_params = (3 * embed_dim * embed_dim) + (3 * embed_dim)
    out_proj_params = (embed_dim * embed_dim) + embed_dim
    mha_params = qkv_params + out_proj_params
    
    # MLP:
    # - linear1 weight: embed_dim * ffn_dim
    # - linear1 bias: ffn_dim
    # - linear2 weight: ffn_dim * embed_dim
    # - linear2 bias: embed_dim
    mlp_params = (embed_dim * ffn_dim + ffn_dim) + (ffn_dim * embed_dim + embed_dim)
    
    # Norm Layers (ln1 and ln2):
    # - weight: embed_dim
    # - bias: embed_dim
    norm_params = 2 * (embed_dim + embed_dim)
    
    single_block_total = mha_params + mlp_params + norm_params
    blocks_total = single_block_total * num_layers

    # 3. Final norm & Language Modeling Head
    # ln_f: LayerNorm
    ln_f_params = embed_dim + embed_dim
    # head: nn.Linear(embed_dim, vocab_size, bias=False)
    head_params = vocab_size * embed_dim
    
    final_layers_total = ln_f_params + head_params

    # Total parameters
    total_params = embeddings_total + blocks_total + final_layers_total

    # Size Calculation (assuming FP32, FP16/BF16, and INT8 quantization)
    # 1 parameter = 4 bytes (FP32), 2 bytes (FP16/BF16), 1 byte (INT8)
    size_fp32_mb = (total_params * 4) / (1024 ** 2)
    size_fp16_mb = (total_params * 2) / (1024 ** 2)
    size_int8_mb = total_params / (1024 ** 2)

    print(f"=== Model Parameter Estimation ===")
    print(f"Token Embeddings:   {tok_emb_params:,}")
    print(f"Position Embeddings: {pos_emb_params:,}")
    print(f"Single Block Size:   {single_block_total:,}")
    print(f"All {num_layers} Blocks:      {blocks_total:,}")
    print(f"LM Head:             {head_params:,}")
    print(f"----------------------------------")
    print(f"Total Parameters:    {total_params:,} (~{total_params/1e6:.2f}M)")
    print(f"----------------------------------")
    print(f"Est. Model Weights Size:")
    print(f"  - FP32 (float32):  {size_fp32_mb:.2f} MB")
    print(f"  - FP16 (float16):  {size_fp16_mb:.2f} MB")
    print(f"  - INT8 (quantized):{size_int8_mb:.2f} MB")
    
    return {
        "total_params": total_params,
        "size_fp32_mb": size_fp32_mb,
        "size_fp16_mb": size_fp16_mb
    }

