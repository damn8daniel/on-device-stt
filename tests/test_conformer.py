"""Tests for Conformer encoder and CTC model."""

import torch
import pytest

from stt.models.conformer import (
    ConformerEncoder,
    ConformerBlock,
    FeedForwardModule,
    ConvolutionModule,
)
from stt.models.attention import MultiHeadSelfAttention, RelativePositionalEncoding
from stt.models.subsampling import ConvSubsampling
from stt.models.ctc import CTCModel


class TestMultiHeadSelfAttention:
    def test_output_shape(self):
        mhsa = MultiHeadSelfAttention(d_model=64, num_heads=4)
        x = torch.randn(2, 50, 64)
        out = mhsa(x)
        assert out.shape == (2, 50, 64)

    def test_with_mask(self):
        mhsa = MultiHeadSelfAttention(d_model=64, num_heads=4)
        x = torch.randn(2, 50, 64)
        mask = torch.ones(2, 1, 50)
        mask[0, 0, 30:] = 0  # mask out last 20 positions for first batch item
        out = mhsa(x, mask=mask)
        assert out.shape == (2, 50, 64)


class TestConvSubsampling:
    def test_output_shape(self):
        sub = ConvSubsampling(input_dim=80, output_dim=64)
        x = torch.randn(2, 80, 100)
        lengths = torch.tensor([100, 80])
        out, new_lengths = sub(x, lengths)
        assert out.shape[0] == 2
        assert out.shape[2] == 64
        # Subsampling factor ~4
        assert out.shape[1] == 25  # 100 // 4

    def test_without_lengths(self):
        sub = ConvSubsampling(input_dim=80, output_dim=64)
        x = torch.randn(1, 80, 200)
        out, lengths = sub(x)
        assert lengths is None
        assert out.shape[0] == 1


class TestConformerBlock:
    def test_output_shape(self):
        block = ConformerBlock(
            d_model=64, num_heads=4, d_ff=256, conv_kernel_size=15
        )
        x = torch.randn(2, 50, 64)
        out = block(x)
        assert out.shape == (2, 50, 64)


class TestConformerEncoder:
    def test_output_shape(self):
        encoder = ConformerEncoder(
            input_dim=80, encoder_dim=64, num_heads=4,
            num_layers=2, feed_forward_dim=256, conv_kernel_size=15,
        )
        x = torch.randn(2, 80, 100)
        lengths = torch.tensor([100, 80])
        out, new_lengths = encoder(x, lengths)
        assert out.shape[0] == 2
        assert out.shape[2] == 64

    def test_output_lengths(self):
        encoder = ConformerEncoder(input_dim=80, encoder_dim=64)
        lengths = torch.tensor([100, 200, 50])
        new_lengths = encoder.get_output_lengths(lengths)
        # After 2x stride-2 conv: ceil(ceil(L/2)/2)
        assert new_lengths[0] == 26  # ceil(ceil(100/2)/2) = ceil(51/2) = 26


class TestCTCModel:
    def test_forward(self):
        model = CTCModel(
            input_dim=80, encoder_dim=64, num_heads=4, num_layers=2,
            feed_forward_dim=256, conv_kernel_size=15, vocab_size=50,
        )
        x = torch.randn(2, 80, 100)
        lengths = torch.tensor([100, 80])
        log_probs, out_lengths = model(x, lengths)
        assert log_probs.shape[0] == 2
        assert log_probs.shape[2] == 50

    def test_loss(self):
        model = CTCModel(
            input_dim=80, encoder_dim=64, num_heads=4, num_layers=2,
            feed_forward_dim=256, conv_kernel_size=15, vocab_size=50,
        )
        x = torch.randn(2, 80, 100)
        lengths = torch.tensor([100, 80])
        targets = torch.randint(1, 50, (2, 10))
        target_lengths = torch.tensor([10, 8])

        loss = model.compute_loss(x, lengths, targets, target_lengths)
        assert loss.dim() == 0  # scalar
        assert loss.item() > 0

    def test_greedy_decode(self):
        model = CTCModel(
            input_dim=80, encoder_dim=64, num_heads=4, num_layers=2,
            feed_forward_dim=256, conv_kernel_size=15, vocab_size=50,
        )
        model.eval()
        x = torch.randn(2, 80, 100)
        decoded = model.greedy_decode(x)
        assert len(decoded) == 2
        assert all(isinstance(seq, list) for seq in decoded)

    def test_num_parameters(self):
        model = CTCModel(
            input_dim=80, encoder_dim=64, num_heads=4, num_layers=2,
            feed_forward_dim=256, conv_kernel_size=15, vocab_size=50,
        )
        assert model.num_parameters > 0
