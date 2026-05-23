# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## Project Overview

Modern Encoder-Decoder Transformer with RoPE, GQA (Grouped Query Attention), SwiGLU FFN, and RMSNorm — the same
components used by LLaMA/Mistral/Qwen. Dual CPU/GPU implementations with 210 tests (97% coverage).

## Commands

```bash
# Activate virtual environment
source .venv/bin/activate

# Run all tests
PYTHONPATH=. python -m pytest tests/ -v

# Run tests with coverage (CI requirement: >=85%)
PYTHONPATH=. python -m pytest tests/ -v \
  --cov=rope_transformer --cov=rope_transformer_gpu \
  --cov-report=term-missing --cov-fail-under=85

# Run a single test file
PYTHONPATH=. python -m pytest tests/test_rope_unit.py -v

# Run a single test
PYTHONPATH=. python -m pytest tests/test_rope_unit.py::TestRopeUnit::test_rope_norm_preservation -v

# Generate golden data (run once after code changes, commit the .pt files)
PYTHONPATH=. python tests/golden_data/generate_golden.py

# Quick smoke test
PYTHONPATH=. python -c "
from rope_transformer.config import ModelConfig
from rope_transformer.model import EncoderDecoderModel
import torch
c = ModelConfig(vocab_size=100, d_model=32, num_heads=4, num_kv_heads=2,
                d_ff=64, num_encoder_layers=1, num_decoder_layers=1, max_seq_len=64)
m = EncoderDecoderModel(c)
print(m(torch.randint(0,100,(1,4)), torch.randint(0,100,(1,4))).shape)
"
```

## Architecture

Encoder-Decoder (not decoder-only) with modern LLM components:

```
Encoder: TokenEmbedding → N×[RMSNorm → SelfAttn(bidirectional) → + → RMSNorm → SwiGLU → +] → RMSNorm
Decoder: TokenEmbedding → N×[RMSNorm → SelfAttn(causal) → + → RMSNorm → CrossAttn(→enc) → + → RMSNorm → SwiGLU → +] → RMSNorm
```

- **Pre-RMSNorm** (not Post-LayerNorm) — norm before each sublayer
- **GQA** — num_kv_heads ≤ num_heads; K/V repeat_interleave to match Q heads
- **RoPE** — applied to Q and K (not V) in both self-attention and cross-attention
- **SwiGLU** — SiLU(gate(x)) * up(x) projected by down
- **No bias** — all Linear layers are bias=False

### CPU vs GPU versions

| | `rope_transformer/` | `rope_transformer_gpu/` |
|---|---|---|
| Purpose | Reference, readable | Production, optimized |
| Code | Standard PyTorch ops | Same math, GPU-friendly layout |
| Tests | Golden data baseline | Must match CPU (atol=1e-6) |

Both run on CPU. GPU version uses optimized memory patterns appropriate for CUDA.

## Test Structure

4 orthogonal verification methods + boundary/exception/stability testing:

1. **Mathematical properties** — RoPE norm preservation, relative position, orthogonality
2. **Reference implementation** — Slow explicit for-loop version as ground truth
3. **Autograd gradient** — gradcheck + finite differences
4. **Golden data regression** — Fixed seed data, committed to git, compared every CI run

Golden data workflow: run `generate_golden.py` once → commit `*.pt` files → `test_data_regression.py` loads them.

## Key Module Details

- `rope.py`: `_detect_seq_len()` uses convention: dim>2 → seq_len at dim 1; dim≤2 → at dim 0
- `attention.py`: Uses `F.scaled_dot_product_attention` with `is_causal` flag
- `model.py`: `generate()` recomputes full decoder each step (no incremental KV cache in generate)
- GQA expansion: `k.unsqueeze(3).expand(-1,-1,-1,num_kv_groups,-1).reshape(B,S,num_heads,head_dim)`
- `config.py`: `__post_init__` validates d_model % num_heads, num_heads % num_kv_heads, head_dim % 2
