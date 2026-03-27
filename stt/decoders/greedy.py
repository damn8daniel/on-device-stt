"""Greedy CTC decoder for real-time inference.

Simple and fast: take argmax at each timestep, collapse consecutive
duplicates and remove blanks. O(T) complexity.
"""

from __future__ import annotations

import torch
import numpy as np


class GreedyDecoder:
    """Greedy CTC decoder.

    Takes log-probability output from the CTC model and produces text
    by selecting the most probable token at each timestep.

    Args:
        blank_id: CTC blank token index
        idx_to_char: mapping from token index to character
    """

    def __init__(
        self,
        blank_id: int = 0,
        idx_to_char: dict[int, str] | None = None,
    ):
        self.blank_id = blank_id
        self.idx_to_char = idx_to_char or {}

    def decode(
        self,
        log_probs: torch.Tensor | np.ndarray,
        lengths: torch.Tensor | np.ndarray | None = None,
    ) -> list[list[int]]:
        """Decode a batch of CTC log-probabilities.

        Args:
            log_probs: (batch, time, vocab) log probabilities
            lengths: (batch,) valid timestep counts

        Returns:
            List of decoded token ID sequences
        """
        if isinstance(log_probs, torch.Tensor):
            log_probs = log_probs.detach().cpu().numpy()
        if isinstance(lengths, torch.Tensor):
            lengths = lengths.detach().cpu().numpy()

        batch_size = log_probs.shape[0]
        results = []

        for i in range(batch_size):
            seq = log_probs[i]
            if lengths is not None:
                seq = seq[: int(lengths[i])]

            # Argmax
            best = np.argmax(seq, axis=-1)

            # CTC collapse
            tokens = self._ctc_collapse(best.tolist())
            results.append(tokens)

        return results

    def decode_to_string(
        self,
        log_probs: torch.Tensor | np.ndarray,
        lengths: torch.Tensor | np.ndarray | None = None,
    ) -> list[str]:
        """Decode to text strings.

        Args:
            log_probs: (batch, time, vocab)
            lengths: (batch,)

        Returns:
            List of decoded text strings
        """
        token_seqs = self.decode(log_probs, lengths)
        return [self._tokens_to_string(tokens) for tokens in token_seqs]

    def decode_streaming(
        self,
        log_probs_chunk: np.ndarray,
        state: dict | None = None,
    ) -> tuple[list[int], dict]:
        """Decode a single streaming chunk with state.

        Handles the boundary between chunks to avoid cutting tokens.

        Args:
            log_probs_chunk: (time, vocab) for one chunk
            state: decoder state from previous chunk

        Returns:
            (new_tokens, new_state)
        """
        if state is None:
            state = {"prev_token": self.blank_id}

        best = np.argmax(log_probs_chunk, axis=-1)
        tokens = []
        prev = state["prev_token"]

        for t in best.tolist():
            if t != prev:
                if t != self.blank_id:
                    tokens.append(t)
                prev = t

        new_state = {"prev_token": prev}
        return tokens, new_state

    def _ctc_collapse(self, sequence: list[int]) -> list[int]:
        """Remove consecutive duplicates and blank tokens."""
        tokens = []
        prev = self.blank_id
        for t in sequence:
            if t != prev:
                if t != self.blank_id:
                    tokens.append(t)
                prev = t
        return tokens

    def _tokens_to_string(self, tokens: list[int]) -> str:
        """Convert token IDs to a string using idx_to_char mapping."""
        if not self.idx_to_char:
            return " ".join(str(t) for t in tokens)
        return "".join(self.idx_to_char.get(t, "?") for t in tokens)
