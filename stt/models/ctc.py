"""CTC (Connectionist Temporal Classification) model.

Wraps the Conformer encoder with a linear projection to vocabulary size
and CTC loss computation. This is the complete end-to-end ASR model.
"""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F

from stt.models.conformer import ConformerEncoder


class CTCModel(nn.Module):
    """CTC-based ASR model = Conformer encoder + linear CTC head.

    Args:
        input_dim: mel spectrogram feature dimension
        encoder_dim: Conformer hidden dimension
        num_heads: number of attention heads
        num_layers: number of Conformer blocks
        feed_forward_dim: FFN expansion dimension
        conv_kernel_size: convolution kernel size
        dropout: dropout rate
        vocab_size: output vocabulary size (including blank)
        blank_id: CTC blank token ID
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
        vocab_size: int = 128,
        blank_id: int = 0,
    ):
        super().__init__()
        self.blank_id = blank_id
        self.vocab_size = vocab_size

        self.encoder = ConformerEncoder(
            input_dim=input_dim,
            encoder_dim=encoder_dim,
            num_heads=num_heads,
            num_layers=num_layers,
            feed_forward_dim=feed_forward_dim,
            conv_kernel_size=conv_kernel_size,
            dropout=dropout,
        )

        # CTC projection: encoder_dim -> vocab_size
        self.ctc_head = nn.Linear(encoder_dim, vocab_size)

    def forward(
        self,
        features: torch.Tensor,
        feature_lengths: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor | None]:
        """Forward pass: features -> log probabilities.

        Args:
            features: (batch, n_mels, n_frames)
            feature_lengths: (batch,) frame counts

        Returns:
            (log_probs, output_lengths)
            log_probs: (batch, time, vocab_size) — log softmax output
        """
        encoder_out, out_lengths = self.encoder(features, feature_lengths)
        logits = self.ctc_head(encoder_out)  # (B, T, V)
        log_probs = F.log_softmax(logits, dim=-1)
        return log_probs, out_lengths

    def compute_loss(
        self,
        features: torch.Tensor,
        feature_lengths: torch.Tensor,
        targets: torch.Tensor,
        target_lengths: torch.Tensor,
    ) -> torch.Tensor:
        """Compute CTC loss.

        Args:
            features: (batch, n_mels, n_frames)
            feature_lengths: (batch,) — number of frames per sample
            targets: (batch, max_target_len) — target token IDs
            target_lengths: (batch,) — number of tokens per target

        Returns:
            Scalar CTC loss
        """
        log_probs, out_lengths = self.forward(features, feature_lengths)

        # CTC loss expects (T, B, V)
        log_probs = log_probs.transpose(0, 1)

        loss = F.ctc_loss(
            log_probs,
            targets,
            out_lengths,
            target_lengths,
            blank=self.blank_id,
            reduction="mean",
            zero_infinity=True,
        )
        return loss

    def greedy_decode(
        self,
        features: torch.Tensor,
        feature_lengths: torch.Tensor | None = None,
    ) -> list[list[int]]:
        """Simple greedy CTC decoding (argmax + collapse).

        Args:
            features: (batch, n_mels, n_frames)
            feature_lengths: optional lengths

        Returns:
            List of decoded token ID sequences (one per batch item)
        """
        log_probs, out_lengths = self.forward(features, feature_lengths)
        predictions = log_probs.argmax(dim=-1)  # (B, T)

        decoded = []
        for i in range(predictions.shape[0]):
            seq = predictions[i]
            if out_lengths is not None:
                seq = seq[: out_lengths[i]]

            # CTC collapse: remove consecutive duplicates and blanks
            tokens = []
            prev = self.blank_id
            for t in seq.tolist():
                if t != prev:
                    if t != self.blank_id:
                        tokens.append(t)
                    prev = t
            decoded.append(tokens)

        return decoded

    @property
    def num_parameters(self) -> int:
        """Total number of trainable parameters."""
        return sum(p.numel() for p in self.parameters() if p.requires_grad)
