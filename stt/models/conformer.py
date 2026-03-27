"""Conformer encoder: convolution-augmented transformer for speech.

Reference: Gulati et al., "Conformer: Convolution-augmented Transformer for
Speech Recognition", 2020.

Architecture per block:
    x -> FeedForward(1/2) -> MHSA -> ConvModule -> FeedForward(1/2) -> LayerNorm

The key insight is combining local (convolution) and global (self-attention)
context in a single block.
"""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F

from stt.models.attention import MultiHeadSelfAttention
from stt.models.subsampling import ConvSubsampling


class FeedForwardModule(nn.Module):
    """Position-wise feed-forward with expansion, Swish activation, and dropout.

    FFN(x) = Dropout(Linear(Swish(Linear(x))))
    Used as half-step residuals in Conformer.
    """

    def __init__(self, d_model: int, d_ff: int, dropout: float = 0.1):
        super().__init__()
        self.layer_norm = nn.LayerNorm(d_model)
        self.linear1 = nn.Linear(d_model, d_ff)
        self.activation = nn.SiLU()  # Swish
        self.dropout1 = nn.Dropout(dropout)
        self.linear2 = nn.Linear(d_ff, d_model)
        self.dropout2 = nn.Dropout(dropout)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.layer_norm(x)
        x = self.linear1(x)
        x = self.activation(x)
        x = self.dropout1(x)
        x = self.linear2(x)
        x = self.dropout2(x)
        return x


class ConvolutionModule(nn.Module):
    """Conformer convolution module.

    Architecture:
        LayerNorm -> Pointwise Conv -> GLU -> Depthwise Conv ->
        BatchNorm -> Swish -> Pointwise Conv -> Dropout

    The depthwise convolution captures local context, complementing
    the global context from self-attention.
    """

    def __init__(
        self,
        d_model: int,
        kernel_size: int = 31,
        dropout: float = 0.1,
    ):
        super().__init__()
        assert kernel_size % 2 == 1, "Kernel size must be odd for same padding"

        self.layer_norm = nn.LayerNorm(d_model)

        # Pointwise expansion (x2 for GLU)
        self.pointwise_conv1 = nn.Conv1d(
            d_model, 2 * d_model, kernel_size=1
        )
        self.glu = nn.GLU(dim=1)

        # Depthwise convolution
        self.depthwise_conv = nn.Conv1d(
            d_model,
            d_model,
            kernel_size=kernel_size,
            padding=(kernel_size - 1) // 2,
            groups=d_model,
        )
        self.batch_norm = nn.BatchNorm1d(d_model)
        self.activation = nn.SiLU()  # Swish

        # Pointwise projection
        self.pointwise_conv2 = nn.Conv1d(d_model, d_model, kernel_size=1)
        self.dropout = nn.Dropout(dropout)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Forward pass.

        Args:
            x: (batch, seq_len, d_model)

        Returns:
            (batch, seq_len, d_model)
        """
        x = self.layer_norm(x)

        # (B, T, D) -> (B, D, T) for Conv1d
        x = x.transpose(1, 2)

        x = self.pointwise_conv1(x)  # (B, 2D, T)
        x = self.glu(x)              # (B, D, T)
        x = self.depthwise_conv(x)   # (B, D, T)
        x = self.batch_norm(x)
        x = self.activation(x)
        x = self.pointwise_conv2(x)  # (B, D, T)
        x = self.dropout(x)

        # Back to (B, T, D)
        return x.transpose(1, 2)


class ConformerBlock(nn.Module):
    """Single Conformer block.

    x -> x + 0.5 * FFN(x)
      -> x + MHSA(x)
      -> x + ConvModule(x)
      -> x + 0.5 * FFN(x)
      -> LayerNorm(x)
    """

    def __init__(
        self,
        d_model: int,
        num_heads: int,
        d_ff: int,
        conv_kernel_size: int = 31,
        dropout: float = 0.1,
    ):
        super().__init__()
        self.ff1 = FeedForwardModule(d_model, d_ff, dropout)
        self.mhsa = MultiHeadSelfAttention(d_model, num_heads, dropout)
        self.mhsa_norm = nn.LayerNorm(d_model)
        self.conv = ConvolutionModule(d_model, conv_kernel_size, dropout)
        self.ff2 = FeedForwardModule(d_model, d_ff, dropout)
        self.final_norm = nn.LayerNorm(d_model)

    def forward(
        self,
        x: torch.Tensor,
        mask: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """Forward pass.

        Args:
            x: (batch, seq_len, d_model)
            mask: optional attention mask

        Returns:
            (batch, seq_len, d_model)
        """
        # First half-step FFN
        x = x + 0.5 * self.ff1(x)

        # Multi-head self-attention
        residual = x
        x = self.mhsa_norm(x)
        x = residual + self.mhsa(x, mask=mask)

        # Convolution module
        x = x + self.conv(x)

        # Second half-step FFN
        x = x + 0.5 * self.ff2(x)

        # Final layer norm
        x = self.final_norm(x)

        return x


class ConformerEncoder(nn.Module):
    """Complete Conformer encoder for speech recognition.

    Pipeline:
        mel spectrogram -> ConvSubsampling -> Conformer blocks -> encoder output

    Args:
        input_dim: input feature dimension (n_mels)
        encoder_dim: model dimension
        num_heads: number of attention heads
        num_layers: number of Conformer blocks
        feed_forward_dim: FFN hidden dimension
        conv_kernel_size: kernel size for convolution module
        dropout: dropout rate
        subsampling_factor: temporal subsampling factor (4 = two stride-2 convs)
    """

    def __init__(
        self,
        input_dim: int = 80,
        encoder_dim: int = 256,
        num_heads: int = 4,
        num_layers: int = 12,
        feed_forward_dim: int = 1024,
        conv_kernel_size: int = 31,
        dropout: float = 0.1,
        subsampling_factor: int = 4,
    ):
        super().__init__()

        self.subsampling = ConvSubsampling(input_dim, encoder_dim)

        self.blocks = nn.ModuleList([
            ConformerBlock(
                d_model=encoder_dim,
                num_heads=num_heads,
                d_ff=feed_forward_dim,
                conv_kernel_size=conv_kernel_size,
                dropout=dropout,
            )
            for _ in range(num_layers)
        ])

        self.encoder_dim = encoder_dim

    def forward(
        self,
        x: torch.Tensor,
        lengths: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor | None]:
        """Encode mel spectrogram features.

        Args:
            x: (batch, n_mels, n_frames) — mel spectrogram
            lengths: (batch,) — original frame lengths

        Returns:
            (encoder_output, output_lengths)
            encoder_output: (batch, subsampled_frames, encoder_dim)
        """
        # Convolutional subsampling
        x, lengths = self.subsampling(x, lengths)

        # Create attention mask from lengths
        mask = None
        if lengths is not None:
            max_len = x.size(1)
            mask = (
                torch.arange(max_len, device=x.device).unsqueeze(0)
                < lengths.unsqueeze(1)
            ).unsqueeze(1)  # (B, 1, T)

        # Conformer blocks
        for block in self.blocks:
            x = block(x, mask=mask)

        return x, lengths

    def get_output_lengths(self, input_lengths: torch.Tensor) -> torch.Tensor:
        """Compute output lengths after subsampling.

        Args:
            input_lengths: (batch,) — input frame lengths

        Returns:
            (batch,) — output lengths after subsampling
        """
        lengths = ((input_lengths - 1) // 2 + 1)
        lengths = ((lengths - 1) // 2 + 1)
        return lengths
