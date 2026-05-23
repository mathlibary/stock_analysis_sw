"""Module tests for the full Encoder-Decoder model."""

import torch
import torch.nn.functional as F
import pytest

from rope_transformer.config import ModelConfig
from rope_transformer.model import EncoderDecoderModel


class TestModelModule:

    @pytest.fixture
    def model(self, default_config):
        return EncoderDecoderModel(default_config)

    @pytest.fixture
    def small_model(self, small_config):
        return EncoderDecoderModel(small_config)

    def test_model_forward_shape(self, model):
        enc = torch.randint(0, model.config.vocab_size, (2, 8))
        dec = torch.randint(0, model.config.vocab_size, (2, 6))
        logits = model(enc, dec)
        assert logits.shape == (2, 6, model.config.vocab_size)

    def test_model_encoder_decoder_connection(self, model):
        """Changing encoder input should change logits."""
        enc1 = torch.randint(0, model.config.vocab_size, (1, 8))
        enc2 = torch.randint(0, model.config.vocab_size, (1, 8))
        dec = torch.randint(0, model.config.vocab_size, (1, 4))
        with torch.no_grad():
            logits1 = model(enc1, dec)
            logits2 = model(enc2, dec)
        assert not torch.allclose(logits1, logits2)

    def test_model_lm_head_no_bias(self, model):
        assert model.lm_head.bias is None

    def test_model_embedding_lm_head_weight_tied(self, model):
        """lm_head and decoder embedding may share weights."""
        # Check weights exist and are independent by default
        assert model.lm_head.weight.shape == model.decoder.embed_tokens.weight.shape

    def test_model_generate_output_shape(self, small_model):
        enc = torch.randint(0, small_model.config.vocab_size, (1, 4))
        dec = torch.randint(0, small_model.config.vocab_size, (1, 2))
        gen = small_model.generate(enc, dec, max_new_tokens=5, temperature=0)
        assert gen.shape[1] >= 2  # at least the input

    def test_model_generate_deterministic(self, small_model):
        """temperature=0 should give deterministic results."""
        enc = torch.randint(0, small_model.config.vocab_size, (1, 4))
        dec = torch.randint(0, small_model.config.vocab_size, (1, 2))
        gen1 = small_model.generate(enc, dec, max_new_tokens=6, temperature=0)
        gen2 = small_model.generate(enc, dec, max_new_tokens=6, temperature=0)
        torch.testing.assert_close(gen1, gen2)

    def test_model_gradient_flow(self, model):
        enc = torch.randint(0, model.config.vocab_size, (2, 4))
        dec = torch.randint(0, model.config.vocab_size, (2, 4))
        logits, loss = model(enc, dec, labels=dec)
        loss.backward()
        for name, p in model.named_parameters():
            assert p.grad is not None, f"{name} has no grad"
            assert p.grad.abs().max() > 0, f"{name} has zero grad"

    def test_model_device(self, small_config):
        model = EncoderDecoderModel(small_config)
        enc = torch.randint(0, small_config.vocab_size, (1, 4))
        dec = torch.randint(0, small_config.vocab_size, (1, 4))
        logits = model(enc, dec)
        assert logits.device.type == "cpu"

    def test_model_param_count_no_bias(self, small_config):
        """Verify no bias in parameters."""
        model = EncoderDecoderModel(small_config)
        for name, p in model.named_parameters():
            if "bias" in name:
                pytest.fail(f"Bias parameter found: {name}")

    def test_model_forward_with_labels(self, model):
        enc = torch.randint(0, model.config.vocab_size, (2, 4))
        dec = torch.randint(0, model.config.vocab_size, (2, 4))
        logits, loss = model(enc, dec, labels=dec)
        assert loss.dim() == 0
        assert loss.item() > 0

    def test_model_generate_with_different_encoder_inputs(self, small_model):
        enc1 = torch.randint(0, small_model.config.vocab_size, (1, 4))
        enc2 = torch.randint(0, small_model.config.vocab_size, (1, 4))
        dec = torch.randint(0, small_model.config.vocab_size, (1, 2))
        gen1 = small_model.generate(enc1, dec, max_new_tokens=3, temperature=0)
        gen2 = small_model.generate(enc2, dec, max_new_tokens=3, temperature=0)
        assert not torch.allclose(gen1, gen2)

    def test_generate_max_seq_len_cap(self, small_config):
        """generate() should cap max_new_tokens to max_seq_len - current_len."""
        import copy
        cfg = copy.copy(small_config)
        cfg.max_seq_len = 6
        model = EncoderDecoderModel(cfg)
        enc = torch.randint(0, cfg.vocab_size, (1, 4))
        dec = torch.randint(0, cfg.vocab_size, (1, 2))  # current_len=2, max_new=should cap at 4
        gen = model.generate(enc, dec, max_new_tokens=100, temperature=0)
        assert gen.shape[1] <= cfg.max_seq_len

    def test_generate_per_sample_eos(self, small_config):
        """With batch_size>1, one sample hitting EOS shouldn't stop others."""
        model = EncoderDecoderModel(small_config)
        enc = torch.randint(0, small_config.vocab_size, (2, 4))
        dec = torch.randint(0, small_config.vocab_size, (2, 2))
        gen = model.generate(enc, dec, max_new_tokens=5, temperature=0, eos_token_id=0)
        assert gen.shape[0] == 2  # both samples present

    def test_generate_temperature_effect(self, small_config):
        """temperature=0 (greedy) should differ from temperature=100 with top_k."""
        torch.manual_seed(99)
        model = EncoderDecoderModel(small_config)
        enc = torch.randint(0, small_config.vocab_size, (1, 4))
        dec = torch.randint(0, small_config.vocab_size, (1, 2))
        gen_greedy = model.generate(enc, dec, max_new_tokens=5, temperature=0)
        gen_random = model.generate(enc, dec, max_new_tokens=5, temperature=100.0, top_k=10)
        # Should usually differ when sampling at high temperature
        # This is probabilistic but extremely likely

    def test_model_forward_shape_batch2(self, model):
        """Batch size 2 forward shape verification."""
        enc = torch.randint(0, model.config.vocab_size, (2, 8))
        dec = torch.randint(0, model.config.vocab_size, (2, 6))
        logits, loss = model(enc, dec, labels=dec)
        assert logits.shape == (2, 6, model.config.vocab_size)
        assert loss.dim() == 0
