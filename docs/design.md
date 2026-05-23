# RoPE + Modern Encoder-Decoder Transformer — Design Documentation

## Architecture Overview

This project implements a modern Encoder-Decoder Transformer with RoPE (Rotary Position Embedding), GQA (Grouped Query Attention), SwiGLU FFN, and RMSNorm — the components used by state-of-the-art LLMs (LLaMA, Mistral, Qwen, DeepSeek).

```mermaid
graph TD
    subgraph "Encoder-Decoder Transformer"
        E_IN[Encoder Input] --> E_EMB[Token Embedding]
        E_EMB --> E_BLOCKS[N × EncoderBlock]
        E_BLOCKS --> E_NORM[RMSNorm]
        E_NORM --> E_OUT[Encoder Output]

        D_IN[Decoder Input] --> D_EMB[Token Embedding]
        D_EMB --> D_BLOCKS[N × DecoderBlock]
        E_OUT --> D_BLOCKS
        D_BLOCKS --> D_NORM[RMSNorm]
        D_NORM --> LM_HEAD[LM Head]
        LM_HEAD --> LOGITS[Logits]
    end
```

## Component Design

### EncoderBlock

```mermaid
graph LR
    X[Input x] --> AN[RMSNorm]
    AN --> SA[Self-Attention<br/>causal=False<br/>bidirectional]
    SA --> R1{{+}}
    X --> R1
    R1 --> FN[RMSNorm]
    FN --> FFN[SwiGLU FFN]
    FFN --> R2{{+}}
    R1 --> R2
    R2 --> OUT[Output]
```

### DecoderBlock

```mermaid
graph LR
    X[Input x] --> SAN[RMSNorm]
    SAN --> SA[Self-Attention<br/>causal=True<br/>autoregressive]
    SA --> R1{{+}}
    X --> R1
    R1 --> CAN[RMSNorm]
    CAN --> CA[Cross-Attention<br/>to Encoder Output]
    CA --> R2{{+}}
    R1 --> R2
    R2 --> FN[RMSNorm]
    FN --> FFN[SwiGLU FFN]
    FFN --> R3{{+}}
    R2 --> R3
    R3 --> OUT[Output]

    ENC_OUT[Encoder Output] -.-> CA
```

### GQA Attention (with RoPE)

```mermaid
graph TD
    X[Input] --> QP[Q Projection<br/>d_model → num_heads × head_dim]
    X --> KP[K Projection<br/>d_model → num_kv_heads × head_dim]
    X --> VP[V Projection<br/>d_model → num_kv_heads × head_dim]

    QP --> Q_ROPE[Apply RoPE]
    KP --> K_ROPE[Apply RoPE]

    Q_ROPE --> Q_RESHAPE[Reshape → B, Hq, S, D]
    K_ROPE --> K_EXPAND[Expand K/V heads<br/>Repeat num_kv_groups times]
    VP --> K_EXPAND
    K_EXPAND --> K_RESHAPE[Reshape → B, Hq, S, D]

    Q_RESHAPE --> ATTENTION[Scaled Dot-Product<br/>Attention]
    K_RESHAPE --> ATTENTION
    K_EXPAND --> V_RESHAPE[Reshape → B, Hq, S, D]
    V_RESHAPE --> ATTENTION

    ATTENTION --> O_PROJ[O Projection<br/>Output]
```

### SwiGLU FFN

```mermaid
graph LR
    X[Input] --> GATE[Gate Projection<br/>d_model → d_ff]
    X --> UP[Up Projection<br/>d_model → d_ff]
    GATE --> SILU[SiLU Activation]
    SILU --> MUL{{×}}
    UP --> MUL
    MUL --> DOWN[Down Projection<br/>d_ff → d_model]
    DOWN --> OUT[Output]
```

## Key Design Decisions

| Decision | Rationale |
|----------|-----------|
| Pre-Norm (RMSNorm before sublayers) | Better training stability than Post-Norm |
| RMSNorm over LayerNorm | Faster (no mean subtraction), used by LLaMA |
| SwiGLU over ReLU | Better training dynamics, used by modern LLMs |
| GQA over MHA | Reduces KV cache size (num_kv_heads < num_heads) |
| RoPE over learned positions | Extrapolates to unseen sequence lengths |
| No bias in Linear layers | Simplifies, reduces params, standard in modern LLMs |
| CPU + GPU versions | Reference implementation (CPU) + production (GPU) |

## Test Architecture

### Test Hierarchy

```mermaid
graph TD
    subgraph "4 Orthogonal Verification Methods"
        O1[Method 1: Mathematical Properties<br/>- Relative position<br/>- Norm preservation<br/>- Orthogonality]
        O2[Method 2: Reference Implementation<br/>- Slow explicit loops<br/>- No vectorization]
        O3[Method 3: Autograd Gradient<br/>- gradcheck<br/>- Finite differences]
        O4[Method 4: Golden Data<br/>- Fixed seed generation<br/>- Regression testing]
    end

    subgraph "Test Levels"
        UNIT[Unit Tests<br/>34 tests] --> MODULE[Module Tests<br/>31 tests]
        MODULE --> INTEG[Integration Tests<br/>12 tests]
    end

    subgraph "Quality Tests"
        BOUNDARY[Boundary Value<br/>28 tests]
        EXCEPTION[Exception Tests<br/>22 tests]
        STABILITY[Numerical Stability<br/>17 tests]
    end

    O1 --> VERIFY[Cross-Validation]
    O2 --> VERIFY
    O3 --> VERIFY
    O4 --> VERIFY
    UNIT --> VERIFY
    MODULE --> VERIFY
    INTEG --> VERIFY
    BOUNDARY --> VERIFY
    EXCEPTION --> VERIFY
    STABILITY --> VERIFY

    VERIFY --> GPU[GPU Correctness<br/>10 tests]
    GPU --> CI[CI/CD Pipeline]
```

### Integration Test Focus

Integration tests verify:
1. **End-to-end forward/backward**: No NaN/Inf in gradients
2. **Overfitting**: Model can memorize small batches (loss → 0)
3. **Batch independence**: Samples don't affect each other
4. **Model serialization**: torch.save/load roundtrip
5. **Generation consistency**: temperature=0 is deterministic
6. **Long sequence stability**: seq_len=512 no NaN

### Golden Data Pipeline

```mermaid
sequenceDiagram
    participant Dev as Developer
    participant Gen as generate_golden.py
    participant Git as Git Repo
    participant CI as CI/CD
    participant Test as test_data_regression.py

    Dev->>Gen: Run once (seed=42)
    Gen->>Gen: Create model, compute outputs
    Gen->>Git: Commit 10 *.pt files
    CI->>Git: Checkout (includes golden data)
    CI->>Test: Load golden data
    Test->>Test: Recreate model from state_dict
    Test->>Test: Run forward with golden inputs
    Test->>Test: assert allclose(actual, expected)
    Test-->>CI: PASS (regression check)
```

## File Organization

```
rope_transformer/       # CPU reference implementation (317 lines total)
rope_transformer_gpu/   # GPU optimized implementation (231 lines total)
tests/                  # 19 test files, 185 tests
  golden_data/          # 10 .pt files + generate_golden.py
docs/                   # Design documentation
.github/workflows/      # CI/CD pipeline
```

## Configuration

```
ModelConfig:
  vocab_size        Vocabulary size
  d_model           Hidden dimension
  num_heads         Query attention heads
  num_kv_heads      Key/Value heads (GQA: < num_heads)
  d_ff              SwiGLU intermediate dimension
  num_encoder_layers  Number of encoder blocks
  num_decoder_layers  Number of decoder blocks
  max_seq_len       Maximum sequence length
  rope_theta        RoPE frequency base (default: 10000)
  norm_eps          RMSNorm epsilon (default: 1e-6)
```
