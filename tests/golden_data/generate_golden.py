"""Generate golden data for regression testing.

Run ONCE after verifying the implementation is correct.
Generated .pt files are committed to git and used by test_data_regression.py.
"""

import os
import torch
from rope_transformer.config import ModelConfig
from rope_transformer.rope import RopeEmbedding, precompute_freqs_cis
from rope_transformer.rms_norm import RMSNorm
from rope_transformer.attention import CausalSelfAttention
from rope_transformer.cross_attention import CrossAttention
from rope_transformer.ffn import SwiGLUFFN
from rope_transformer.encoder import Encoder, EncoderBlock
from rope_transformer.decoder import Decoder, DecoderBlock
from rope_transformer.model import EncoderDecoderModel
from rope_transformer_gpu.model_gpu import EncoderDecoderModelGPU


def main():
    torch.manual_seed(42)
    config = ModelConfig(
        vocab_size=100, d_model=32, num_heads=4, num_kv_heads=2,
        d_ff=64, num_encoder_layers=2, num_decoder_layers=2,
        max_seq_len=64
    )

    out_dir = os.path.dirname(os.path.abspath(__file__))
    os.makedirs(out_dir, exist_ok=True)

    # --- RoPE ---
    rope = RopeEmbedding(8, 64)
    x_rope = torch.randn(2, 4, 1, 8)
    with torch.no_grad():
        out_rope = rope(x_rope)
    torch.save({
        "x": x_rope,
        "cos": rope.cos.clone(),
        "sin": rope.sin.clone(),
        "expected_output": out_rope,
    }, os.path.join(out_dir, "rope_golden.pt"))
    print("rope_golden.pt saved")

    # --- RMSNorm ---
    torch.manual_seed(42)
    rms = RMSNorm(8)
    x_rms = torch.randn(2, 4, 8)
    with torch.no_grad():
        out_rms = rms(x_rms)
    torch.save({
        "x": x_rms,
        "state_dict": rms.state_dict(),
        "expected_output": out_rms,
    }, os.path.join(out_dir, "rms_norm_golden.pt"))
    print("rms_norm_golden.pt saved")

    # --- Attention ---
    torch.manual_seed(42)
    attn = CausalSelfAttention(32, 4, 2, 64, causal=False)
    x_attn = torch.randn(1, 4, 32)
    with torch.no_grad():
        out_attn = attn(x_attn)
    torch.save({
        "x": x_attn,
        "state_dict": attn.state_dict(),
        "expected_output": out_attn,
    }, os.path.join(out_dir, "attention_golden.pt"))
    print("attention_golden.pt saved")

    # --- Cross-Attention ---
    torch.manual_seed(42)
    ca = CrossAttention(32, 4, 2, 64)
    x_dec = torch.randn(1, 4, 32)
    x_enc = torch.randn(1, 6, 32)
    with torch.no_grad():
        out_ca = ca(x_dec, x_enc)
    torch.save({
        "x_dec": x_dec,
        "x_enc": x_enc,
        "state_dict": ca.state_dict(),
        "expected_output": out_ca,
    }, os.path.join(out_dir, "cross_attention_golden.pt"))
    print("cross_attention_golden.pt saved")

    # --- FFN ---
    torch.manual_seed(42)
    ffn = SwiGLUFFN(32, 64)
    x_ffn = torch.randn(1, 4, 32)
    with torch.no_grad():
        out_ffn = ffn(x_ffn)
    torch.save({
        "x": x_ffn,
        "state_dict": ffn.state_dict(),
        "expected_output": out_ffn,
    }, os.path.join(out_dir, "ffn_golden.pt"))
    print("ffn_golden.pt saved")

    # --- Encoder ---
    torch.manual_seed(42)
    enc = Encoder(config.vocab_size, config.d_model, config.num_heads,
                  config.num_kv_heads, config.d_ff, config.num_encoder_layers,
                  config.max_seq_len)
    x_enc_ids = torch.randint(0, config.vocab_size, (1, 4))
    with torch.no_grad():
        out_enc = enc(x_enc_ids)
    torch.save({
        "input_ids": x_enc_ids,
        "state_dict": enc.state_dict(),
        "expected_output": out_enc,
    }, os.path.join(out_dir, "encoder_golden.pt"))
    print("encoder_golden.pt saved")

    # --- Decoder ---
    torch.manual_seed(42)
    dec = Decoder(config.vocab_size, config.d_model, config.num_heads,
                  config.num_kv_heads, config.d_ff, config.num_decoder_layers,
                  config.max_seq_len)
    x_dec_ids = torch.randint(0, config.vocab_size, (1, 4))
    enc_out = torch.randn(1, 6, config.d_model)
    with torch.no_grad():
        out_dec = dec(x_dec_ids, enc_out)
    torch.save({
        "input_ids": x_dec_ids,
        "encoder_output": enc_out,
        "state_dict": dec.state_dict(),
        "expected_output": out_dec,
    }, os.path.join(out_dir, "decoder_golden.pt"))
    print("decoder_golden.pt saved")

    # --- Full Model (CPU) ---
    torch.manual_seed(42)
    model = EncoderDecoderModel(config)
    enc_ids = torch.randint(0, config.vocab_size, (1, 4))
    dec_ids = torch.randint(0, config.vocab_size, (1, 4))
    with torch.no_grad():
        logits = model(enc_ids, dec_ids)
        gen = model.generate(enc_ids, dec_ids[:, :2], max_new_tokens=4, temperature=0)
    torch.save({
        "encoder_input_ids": enc_ids,
        "decoder_input_ids": dec_ids,
        "state_dict": model.state_dict(),
        "expected_logits": logits,
        "expected_generate": gen,
    }, os.path.join(out_dir, "model_golden.pt"))
    print("model_golden.pt saved")

    # --- Full Model (GPU version on CPU) ---
    torch.manual_seed(42)
    model_gpu = EncoderDecoderModelGPU(config)
    with torch.no_grad():
        logits_gpu = model_gpu(enc_ids, dec_ids)
        gen_gpu = model_gpu.generate(enc_ids, dec_ids[:, :2], max_new_tokens=4, temperature=0)
    torch.save({
        "encoder_input_ids": enc_ids,
        "decoder_input_ids": dec_ids,
        "state_dict": model_gpu.state_dict(),
        "expected_logits": logits_gpu,
        "expected_generate": gen_gpu,
    }, os.path.join(out_dir, "model_gpu_golden.pt"))
    print("model_gpu_golden.pt saved")

    print("All golden data generated successfully!")


if __name__ == "__main__":
    main()
