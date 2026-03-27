"""Convolutional subsampling layer for the Conformer encoder.

Reduces the temporal resolution of the input features before feeding them
into the Conformer blocks. Standard approach: two Conv2d layers with stride 2,
giving 4x subsampling.
"""

from __future__ import annotations

import torch
import torch.nn as nn


class ConvSubsampling(nn.Module):
    """Convolutional subsampling with factor 4.

    Two layers of Conv2d(stride=2) reduce the sequence length by 4x.
    Input: (batch, n_mels, n_frames) or (batch, 1, n_mels, n_frames)
    Output: (batch, subsampled_frames, output_dim)

    Args:
        input_dim: number of mel bins (input feature dimension)
        output_dim: output dimension (encoder_dim)
    """

    def __init__(self, input_dim: int, output_dim: int):
        super().__init__()
        self.conv = nn.Sequential(
            nn.Conv2d(1, output_dim, kernel_size=3, stride=2, padding=1),
            nn.ReLU(),
            nn.Conv2d(output_dim, output_dim, kernel_size=3, stride=2, padding=1),
            nn.ReLU(),
        )

        # After two stride-2 convolutions, the frequency dim is ceil(input_dim / 4)
        # The linear layer maps flattened conv output to encoder dim
        subsampled_dim = ((input_dim + 1) // 2 + 1) // 2  # ceil division twice
        self.linear = nn.Linear(output_dim * subsampled_dim, output_dim)

    def forward(self, x: torch.Tensor, lengths: torch.Tensor | None = None) -> tuple[torch.Tensor, torch.Tensor | None]:
        """Forward pass.

        Args:
            x: (batch, n_mels, n_frames) — mel spectrogram features
            lengths: (batch,) — original frame lengths

        Returns:
            (output, new_lengths)
            output: (batch, subsampled_frames, output_dim)
            new_lengths: (batch,) — subsampled lengths
        """
        # Reshape: (B, F, T) -> (B, 1, F, T)
        if x.dim() == 3:
            x = x.unsqueeze(1)

        # x: (B, 1, F, T) -> conv -> (B, C, F', T')
        x = self.conv(x)

        batch, channels, freq, time = x.shape

        # Reshape to (B, T', C * F') then project to encoder dim
        x = x.permute(0, 3, 1, 2).contiguous()  # (B, T', C, F')
        x = x.view(batch, time, channels * freq)  # (B, T', C*F')
        x = self.linear(x)  # (B, T', D)

        # Update lengths
        if lengths is not None:
            # Two stride-2 convolutions
            new_lengths = ((lengths - 1) // 2 + 1)
            new_lengths = ((new_lengths - 1) // 2 + 1)
        else:
            new_lengths = None

        return x, new_lengths
