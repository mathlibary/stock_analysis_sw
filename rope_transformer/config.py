"""Model configuration for the modern Encoder-Decoder Transformer."""

from dataclasses import dataclass


@dataclass
class ModelConfig:
    """Configuration for RoPE + Encoder-Decoder Transformer.

    All validation is done in __post_init__ to catch invalid configs early.
    """

    vocab_size: int
    d_model: int
    num_heads: int          # query heads (both encoder and decoder)
    num_kv_heads: int       # key/value heads for GQA
    d_ff: int               # SwiGLU intermediate dim
    num_encoder_layers: int
    num_decoder_layers: int
    max_seq_len: int
    rope_theta: float = 10000.0
    norm_eps: float = 1e-6
    dropout: float = 0.0

    def __post_init__(self):
        if self.vocab_size <= 0:
            raise ValueError(f"vocab_size must be positive, got {self.vocab_size}")
        if self.d_model <= 0:
            raise ValueError(f"d_model must be positive, got {self.d_model}")
        if self.num_heads <= 0:
            raise ValueError(f"num_heads must be positive, got {self.num_heads}")
        if self.num_kv_heads <= 0:
            raise ValueError(f"num_kv_heads must be positive, got {self.num_kv_heads}")
        if self.d_model % self.num_heads != 0:
            raise ValueError(
                f"d_model ({self.d_model}) must be divisible by num_heads ({self.num_heads})"
            )
        if self.num_kv_heads > self.num_heads:
            raise ValueError(
                f"num_kv_heads ({self.num_kv_heads}) must be <= "
                f"num_heads ({self.num_heads})"
            )
        if self.num_heads % self.num_kv_heads != 0:
            raise ValueError(
                f"num_heads ({self.num_heads}) must be divisible by "
                f"num_kv_heads ({self.num_kv_heads})"
            )
        head_dim = self.d_model // self.num_heads
        if head_dim % 2 != 0:
            raise ValueError(
                f"head_dim ({head_dim}) must be even for RoPE"
            )
        if self.d_ff <= 0:
            raise ValueError(f"d_ff must be positive, got {self.d_ff}")
        if self.num_encoder_layers < 0:
            raise ValueError(
                f"num_encoder_layers must be >= 0, got {self.num_encoder_layers}"
            )
        if self.num_decoder_layers < 0:
            raise ValueError(
                f"num_decoder_layers must be >= 0, got {self.num_decoder_layers}"
            )
        if self.max_seq_len <= 0:
            raise ValueError(f"max_seq_len must be positive, got {self.max_seq_len}")
        if self.rope_theta <= 0:
            raise ValueError(f"rope_theta must be positive, got {self.rope_theta}")

    @property
    def head_dim(self) -> int:
        return self.d_model // self.num_heads

    @property
    def num_kv_groups(self) -> int:
        return self.num_heads // self.num_kv_heads
