"""Shared test fixtures for all test files."""

import pytest
import torch

from rope_transformer.config import ModelConfig


@pytest.fixture
def default_config():
    """Default model config for testing - small but functional."""
    return ModelConfig(
        vocab_size=1000,
        d_model=64,
        num_heads=8,
        num_kv_heads=4,
        d_ff=128,
        num_encoder_layers=2,
        num_decoder_layers=2,
        max_seq_len=128,
        rope_theta=10000.0,
        norm_eps=1e-6,
        dropout=0.0,
    )


@pytest.fixture
def small_config():
    """Minimal config for fast testing."""
    return ModelConfig(
        vocab_size=100,
        d_model=32,
        num_heads=4,
        num_kv_heads=2,
        d_ff=64,
        num_encoder_layers=1,
        num_decoder_layers=1,
        max_seq_len=64,
    )


@pytest.fixture
def tiny_config():
    """Tiny config for gradcheck and edge case tests."""
    return ModelConfig(
        vocab_size=10,
        d_model=16,
        num_heads=4,
        num_kv_heads=2,
        d_ff=32,
        num_encoder_layers=1,
        num_decoder_layers=1,
        max_seq_len=32,
    )


@pytest.fixture
def minimal_config():
    """Absolute minimum config for boundary tests."""
    return ModelConfig(
        vocab_size=2,
        d_model=8,
        num_heads=2,
        num_kv_heads=1,
        d_ff=8,
        num_encoder_layers=1,
        num_decoder_layers=1,
        max_seq_len=16,
    )


@pytest.fixture
def deep_config():
    """Deep model config for gradient flow tests."""
    return ModelConfig(
        vocab_size=100,
        d_model=32,
        num_heads=4,
        num_kv_heads=2,
        d_ff=64,
        num_encoder_layers=12,
        num_decoder_layers=12,
        max_seq_len=64,
    )


@pytest.fixture
def mha_config():
    """Config with num_kv_heads == num_heads (standard MHA)."""
    return ModelConfig(
        vocab_size=100,
        d_model=32,
        num_heads=4,
        num_kv_heads=4,
        d_ff=64,
        num_encoder_layers=1,
        num_decoder_layers=1,
        max_seq_len=64,
    )


@pytest.fixture(autouse=True)
def set_seed():
    """Ensure deterministic behavior across tests."""
    torch.manual_seed(42)
