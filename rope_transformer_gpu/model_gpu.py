"""GPU-optimized Encoder-Decoder Transformer model."""

import torch
import torch.nn as nn
import torch.nn.functional as F

from rope_transformer.config import ModelConfig
from rope_transformer_gpu.encoder_gpu import EncoderGPU
from rope_transformer_gpu.decoder_gpu import DecoderGPU


class EncoderDecoderModelGPU(nn.Module):
    """GPU-optimized Encoder-Decoder Transformer model."""

    def __init__(self, config: ModelConfig):
        super().__init__()
        self.config = config
        self.encoder = EncoderGPU(
            vocab_size=config.vocab_size,
            d_model=config.d_model,
            num_heads=config.num_heads,
            num_kv_heads=config.num_kv_heads,
            d_ff=config.d_ff,
            num_layers=config.num_encoder_layers,
            max_seq_len=config.max_seq_len,
            rope_theta=config.rope_theta,
            norm_eps=config.norm_eps,
            dropout=config.dropout,
        )
        self.decoder = DecoderGPU(
            vocab_size=config.vocab_size,
            d_model=config.d_model,
            num_heads=config.num_heads,
            num_kv_heads=config.num_kv_heads,
            d_ff=config.d_ff,
            num_layers=config.num_decoder_layers,
            max_seq_len=config.max_seq_len,
            rope_theta=config.rope_theta,
            norm_eps=config.norm_eps,
            dropout=config.dropout,
        )
        self.lm_head = nn.Linear(config.d_model, config.vocab_size, bias=False)

    def forward(
        self,
        encoder_input_ids: torch.Tensor,
        decoder_input_ids: torch.Tensor,
        labels: torch.Tensor = None,
    ):
        encoder_output = self.encoder(encoder_input_ids)
        decoder_output = self.decoder(decoder_input_ids, encoder_output)
        logits = self.lm_head(decoder_output)

        if labels is not None:
            loss = F.cross_entropy(
                logits.view(-1, self.config.vocab_size),
                labels.view(-1),
                ignore_index=-100,
            )
            return logits, loss
        return logits

    @torch.no_grad()
    def generate(
        self,
        encoder_input_ids: torch.Tensor,
        decoder_input_ids: torch.Tensor,
        max_new_tokens: int = 32,
        temperature: float = 1.0,
        top_k: int = 0,
        eos_token_id: int = None,
    ) -> torch.Tensor:
        self.eval()
        batch_size = encoder_input_ids.shape[0]

        # Cap generation to max_seq_len
        current_len = decoder_input_ids.shape[1]
        max_new_tokens = min(max_new_tokens, self.config.max_seq_len - current_len)

        # Encode once
        encoder_output = self.encoder(encoder_input_ids)

        generated_ids = decoder_input_ids
        unfinished = torch.ones(batch_size, dtype=torch.bool, device=encoder_input_ids.device)

        for _ in range(max_new_tokens):
            if not unfinished.any():
                break

            # Forward full decoder sequence
            decoder_output = self.decoder(generated_ids, encoder_output)
            logits = self.lm_head(decoder_output[:, -1, :])

            # Sample next token
            if temperature <= 1e-6:
                next_token = logits.argmax(dim=-1, keepdim=True)
            else:
                scaled_logits = logits / temperature
                if top_k > 0:
                    k = min(top_k, scaled_logits.shape[-1])
                    top_k_vals, _ = torch.topk(scaled_logits, k=k)
                    scaled_logits[scaled_logits < top_k_vals[:, -1:]] = float("-inf")
                probs = F.softmax(scaled_logits, dim=-1)
                next_token = torch.multinomial(probs, num_samples=1)

            generated_ids = torch.cat([generated_ids, next_token], dim=1)

            # Per-sample EOS: mark finished samples
            if eos_token_id is not None:
                unfinished = unfinished & (next_token.squeeze(-1) != eos_token_id)

        return generated_ids
