from dataclasses import dataclass

from enum import Enum

# Config parameters for the model
# 1) Vocab Size - vocab_size
# 2) Hidden Size (Primary dimension of the model) - hidden_size
# 3) Number of Heads - num_heads
# 4) Number of Layers - num_layers
# 5) Intermediate Size - inter_size
# 6) Positional encoding type - position_encoding
# 7) Attention type (self-attention, cross-attention, etc.) - attention_type
# 8) Normalization type (LayerNorm, BatchNorm, etc.) - norm_type
# 9) Activation function (ReLU, GELU, etc.) - activation
# 10) Dropout rate - dropout 

class Positional_Encoding(Enum):
    LEARNED = "learned"
    SINUSOIDAL = "sinusoidal"
    ROPE = "RoPE"

class Attention_Type(Enum):
    SELF_ATTENTION = "self-attention"
    CROSS_ATTENTION = "cross-attention"
    HYBRID = "hybrid"

class Normalization_Type(Enum):
    LAYER_NORM = "LayerNorm"
    BATCH_NORM = "BatchNorm"

class Activation_Function(Enum):
    RELU = "relu"
    GELU = "gelu"
    SWISH = "swish"
    SILU = "silu"



@dataclass
class ModelConfig:
    """Decoder-style transformer configuration.

    This configuration class stores the common hyperparameters for a GPT-style
    decoder-only transformer. Use it to initialize the model and keep the
    architecture parameters in one place.
    """
    vocab_size: int
    hidden_size: int
    num_heads: int
    num_layers: int
    intermediate_size: int
    max_position_embeddings: int = 512
    position_encoding: Positional_Encoding = Positional_Encoding.LEARNED
    attention_type: Attention_Type = Attention_Type.SELF_ATTENTION
    norm_type: Normalization_Type = Normalization_Type.LAYER_NORM
    activation: Activation_Function = Activation_Function.GELU
    dropout: float = 0.1

    def __post_init__(self):
        if self.hidden_size % self.num_heads != 0:
            raise ValueError("hidden_size must be divisible by num_heads")
        if not (0.0 <= self.dropout <= 1.0):
            raise ValueError("dropout must be between 0.0 and 1.0")

    @property
    def get_intermediate_size(self) -> int:
        return self.intermediate_size
    

