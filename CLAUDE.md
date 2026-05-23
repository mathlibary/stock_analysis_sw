# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## Project Overview

Modern Encoder-Decoder Transformer with RoPE, GQA (Grouped Query Attention), SwiGLU FFN, and RMSNorm — the same
components used by LLaMA/Mistral/Qwen. Dual CPU/GPU implementations with 237 tests (97% coverage).

## Commands

### Setup

```bash
python3.10 -m venv .venv       # Python 3.10+ required
source .venv/bin/activate
pip install -r requirements.txt
```

All subsequent commands require `PYTHONPATH=.` and the virtual environment.

```bash
source .venv/bin/activate

# Run all tests
PYTHONPATH=. python -m pytest tests/ -v

# Run tests with coverage (CI requires >=85%)
PYTHONPATH=. python -m pytest tests/ -v \
  --cov=rope_transformer --cov=rope_transformer_gpu \
  --cov-report=term-missing --cov-fail-under=85

# Run a single test file or test
PYTHONPATH=. python -m pytest tests/test_rope_unit.py -v
PYTHONPATH=. python -m pytest tests/test_rope_unit.py::TestRopeUnit::test_rope_pairwise_rotation -v

# Regenerate golden data (REQUIRED after any code change that affects output)
PYTHONPATH=. python tests/golden_data/generate_golden.py
# Then commit the updated tests/golden_data/*.pt files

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

## CI/CD

`.github/workflows/tests.yml` — runs on push/PR to main. Python 3.10–3.12 matrix (Python 3.10+ required), installs from `requirements.txt`, runs `pytest` with `--cov-fail-under=85`. Test locally with the same commands above (no Docker/act needed — just run pytest).

## Architecture

Encoder-Decoder (not decoder-only) with modern LLM components. Full design doc: `docs/design.md` (7 Mermaid UML diagrams).

```
Encoder: TokenEmbedding → N×[RMSNorm → SelfAttn(bidirectional) → residual → RMSNorm → SwiGLU → residual] → RMSNorm
Decoder: TokenEmbedding → N×[RMSNorm → SelfAttn(causal) → residual → RMSNorm → CrossAttn(→enc) → residual → RMSNorm → SwiGLU → residual] → RMSNorm
```

Core design choices vs 2017 Transformer:
- **Pre-RMSNorm** (not Post-LayerNorm) — no mean subtraction, no bias term
- **SwiGLU** — SiLU(gate(x)) * up(x), then down-projected. FFN upcasts to float32 for fp16/bf16.
- **GQA** — `num_kv_heads` ≤ `num_heads`, must divide evenly. K/V expanded via `unsqueeze+expand`.
- **RoPE** — applied to Q and K only. `head_dim` must be even. `_detect_seq_len()` heuristic: dim>2→seq at dim 1, dim≤2→dim 0.
- **No bias** — all `nn.Linear(..., bias=False)`.

### Cross-module dependency

GPU package (`rope_transformer_gpu/`) imports from CPU package (`rope_transformer/`):
- `rope_gpu.py` imports `precompute_freqs_cis`, `_detect_seq_len` from `rope_transformer.rope`
- `encoder_gpu.py`, `decoder_gpu.py` import `RMSNorm` from `rope_transformer.rms_norm`

Both CPU and GPU versions produce identical outputs (verified by `test_gpu_correctness.py`).

## Test Structure

237 tests across 18 test files + `conftest.py`. 97% code coverage (CI minimum: 85%).

### Test categories

| Category | File | Tests | Purpose |
|----------|------|-------|---------|
| Unit (5 files) | test_{rope,rms_norm,attention,cross_attention,ffn}_unit.py | ~50 | Per-module correctness |
| Module (3 files) | test_{encoder,decoder,model}_module.py | ~33 | Block & stack behavior |
| Integration | test_integration.py | 13 | End-to-end, overfit, generate, save/load |
| Boundary | test_boundary.py | 29 | Edge cases: min/max dims, seq_len=1, etc. |
| Exception | test_exception.py | 19 | Invalid configs, bad inputs, NaN/Inf propagation |
| Stability | test_numerical_stability.py | 16 | Large values, deep models, overflow checks |
| Orthogonal 1 | test_orthogonal_1_property.py | 14 | Math invariants (norm, relative pos, orthogonality) |
| Orthogonal 2 | test_orthogonal_2_reference.py | 8 | Slow reference vs optimized (atol=1e-4/1e-5) |
| Orthogonal 3 | test_orthogonal_3_gradient.py | 8 | `torch.autograd.gradcheck` + finite differences |
| Orthogonal 4 | test_data_regression.py | 10 | Fixed golden `.pt` files, committed to git |
| Orthogonal 5 | test_orthogonal_5_consistency.py | 27 | Internal consistency (scale invariance, residual passthrough, cross=self attn, generate/forward match) |
| GPU correctness | test_gpu_correctness.py | 10 | CPU vs GPU output equality |

### Shared fixtures (`conftest.py`)

- `default_config` — vocab=1000, d=64, 8Q/4KV heads, 2 enc+dec layers
- `small_config` / `tiny_config` — reduced for fast testing
- `mha_config` — `num_kv_heads == num_heads` (standard MHA mode)
- `deep_config` — 12 enc+dec layers for gradient flow tests
- `autouse set_seed` — `torch.manual_seed(42)` before every test

### Golden data workflow

1. Run `python tests/golden_data/generate_golden.py` ONCE after any code change affecting output
2. This produces 9 `.pt` files: `{rope,rms_norm,attention,cross_attention,ffn,encoder,decoder,model,model_gpu}_golden.pt`
3. Each `.pt` contains `{inputs, state_dict, expected_output}` — tests load `state_dict`, run forward, compare
4. Commit the updated `.pt` files
5. CI runs `test_data_regression.py` which loads golden data (NEVER regenerates)

## Key Module Details

- **`config.py`**: `__post_init__` validates: `d_model % num_heads == 0`, `num_heads % num_kv_heads == 0`, `head_dim % 2 == 0`, `num_kv_heads <= num_heads`, positive values for all int fields.
- **`rope.py`**: `apply_rope()` asserts `head_dim % 2 == 0` (raises `ValueError`). `_detect_seq_len()` heuristic: dim>2→seq at dim 1, dim≤2→dim 0. Broadcasting inserts 1s at dim 0 (batch) and dim 2 (extra dims like num_heads).
- **`attention.py`**: Class is `SelfAttention` (renamed from `CausalSelfAttention`; handles both causal and non-causal). Uses `F.scaled_dot_product_attention` with `is_causal` flag. Dead KV cache code removed — `generate()` recomputes full decoder each step instead.
- **`model.py::generate()`**: Recomputes full decoder sequence each step (no incremental KV cache). Caps `max_new_tokens` to `max_seq_len - current_len`. Per-sample EOS: tracks `unfinished` mask — one sample hitting EOS doesn't stop others.
- GQA expansion pattern: `k.unsqueeze(3).expand(-1,-1,-1,num_kv_groups,-1).reshape(B,S,num_heads,head_dim)`
- **`ffn.py`**: Upcasts to float32 only for fp16/bf16 inputs (not float64) to avoid dtype mismatch.
- **GPU version**: Structurally separate but mathematically identical to CPU. Imports `precompute_freqs_cis`, `_detect_seq_len`, and `RMSNorm` from CPU package. All GPU modules pass `test_gpu_correctness.py` (atol=1e-6 for model, 1e-7 for individual ops).

## 编码原则
1.编码前思考：先陈述假设，遇到不确定必须提问，禁止没有依据的情况下猜测或编造
2.简洁优先：只写刚好解决问题的代码，拒绝过度设计，无用抽象和多余功能，降低维护成本
3.手术式修改：严格限制改动范围，只修改与请求直接相关的内容，每一行变更都必须能追溯到原始需求
4.目标驱动：在写代码前，先将模糊指令转化为可验证的成功标准或测试用例，确保交付物可被客观衡量
5.测试驱动开发：在写产品代码前，必须先完成测试用例
6.功能验证：至少要有三种以上的正交验证方法来验证该功能