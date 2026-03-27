"""Beam search CTC decoder with optional language model fusion.

Pure Python implementation (no C++ dependencies). Maintains a beam of
hypotheses and expands them at each timestep using CTC prefix rules.

Key features:
- CTC prefix beam search (handles blank and repeat correctly)
- Optional n-gram LM shallow fusion
- Length normalisation to avoid bias towards short hypotheses
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import TYPE_CHECKING

import numpy as np

if TYPE_CHECKING:
    from stt.decoders.language_model import NgramLanguageModel


@dataclass
class Hypothesis:
    """A single beam search hypothesis."""

    tokens: list[int] = field(default_factory=list)
    # CTC prefix probabilities
    prob_blank: float = 0.0      # log prob ending in blank
    prob_non_blank: float = 0.0  # log prob ending in non-blank
    lm_score: float = 0.0       # accumulated LM score

    @property
    def score(self) -> float:
        """Combined log probability."""
        return _log_add(self.prob_blank, self.prob_non_blank)

    def total_score(self, lm_weight: float = 0.0, length_bonus: float = 0.0) -> float:
        """Total score with LM and length bonus."""
        s = self.score
        s += lm_weight * self.lm_score
        s += length_bonus * len(self.tokens)
        return s


def _log_add(a: float, b: float) -> float:
    """Numerically stable log(exp(a) + exp(b))."""
    if a == float("-inf"):
        return b
    if b == float("-inf"):
        return a
    if a > b:
        return a + math.log1p(math.exp(b - a))
    return b + math.log1p(math.exp(a - b))


class BeamSearchDecoder:
    """CTC prefix beam search decoder with LM fusion.

    Pure Python implementation. At each timestep, extends hypotheses by:
    1. Emitting blank (stays in same state)
    2. Repeating the last token (with blank in between = new token)
    3. Emitting a new token

    Args:
        blank_id: CTC blank token ID
        beam_width: number of hypotheses to keep
        lm: optional n-gram language model
        lm_weight: weight for LM scores (shallow fusion)
        length_bonus: per-token length bonus
        idx_to_char: mapping from token indices to characters
    """

    def __init__(
        self,
        blank_id: int = 0,
        beam_width: int = 10,
        lm: NgramLanguageModel | None = None,
        lm_weight: float = 0.3,
        length_bonus: float = 0.6,
        idx_to_char: dict[int, str] | None = None,
    ):
        self.blank_id = blank_id
        self.beam_width = beam_width
        self.lm = lm
        self.lm_weight = lm_weight
        self.length_bonus = length_bonus
        self.idx_to_char = idx_to_char or {}

    def decode(
        self,
        log_probs: np.ndarray,
        length: int | None = None,
    ) -> list[int]:
        """Decode a single utterance using beam search.

        Args:
            log_probs: (time, vocab_size) log probabilities
            length: valid timestep count

        Returns:
            Best decoded token sequence
        """
        if length is not None:
            log_probs = log_probs[:length]

        T, V = log_probs.shape

        # Initial beam: empty hypothesis
        initial = Hypothesis(
            tokens=[],
            prob_blank=0.0,  # log(1) = 0
            prob_non_blank=float("-inf"),
            lm_score=0.0,
        )

        beam = {(): initial}

        for t in range(T):
            new_beam: dict[tuple, Hypothesis] = {}

            for prefix_key, hyp in beam.items():
                # Option 1: Emit blank — hypothesis stays the same
                new_prob_blank = _log_add(hyp.prob_blank, hyp.prob_non_blank) + log_probs[t, self.blank_id]

                if prefix_key in new_beam:
                    existing = new_beam[prefix_key]
                    existing.prob_blank = _log_add(existing.prob_blank, new_prob_blank)
                else:
                    new_beam[prefix_key] = Hypothesis(
                        tokens=list(hyp.tokens),
                        prob_blank=new_prob_blank,
                        prob_non_blank=float("-inf"),
                        lm_score=hyp.lm_score,
                    )

                # Option 2 & 3: Emit each non-blank token
                for c in range(V):
                    if c == self.blank_id:
                        continue

                    new_prefix = prefix_key + (c,)

                    if hyp.tokens and c == hyp.tokens[-1]:
                        # Repeating last token: only allowed after blank
                        new_prob_nb = hyp.prob_blank + log_probs[t, c]
                        # Also: continuing same token (no new token added)
                        same_key = prefix_key
                        same_prob = hyp.prob_non_blank + log_probs[t, c]
                        if same_key in new_beam:
                            new_beam[same_key].prob_non_blank = _log_add(
                                new_beam[same_key].prob_non_blank, same_prob
                            )
                        else:
                            new_beam[same_key] = Hypothesis(
                                tokens=list(hyp.tokens),
                                prob_blank=float("-inf"),
                                prob_non_blank=same_prob,
                                lm_score=hyp.lm_score,
                            )
                    else:
                        # New token
                        new_prob_nb = _log_add(hyp.prob_blank, hyp.prob_non_blank) + log_probs[t, c]

                    # LM score for new token
                    lm_score = hyp.lm_score
                    if self.lm is not None and c in self.idx_to_char:
                        char = self.idx_to_char[c]
                        context = [self.idx_to_char.get(tok, "?") for tok in hyp.tokens[-2:]]
                        lm_score += self.lm.score_next(context, char)

                    if new_prefix in new_beam:
                        existing = new_beam[new_prefix]
                        existing.prob_non_blank = _log_add(existing.prob_non_blank, new_prob_nb)
                    else:
                        new_beam[new_prefix] = Hypothesis(
                            tokens=list(hyp.tokens) + [c],
                            prob_blank=float("-inf"),
                            prob_non_blank=new_prob_nb,
                            lm_score=lm_score,
                        )

            # Prune to beam_width
            sorted_beam = sorted(
                new_beam.items(),
                key=lambda kv: kv[1].total_score(self.lm_weight, self.length_bonus),
                reverse=True,
            )
            beam = dict(sorted_beam[: self.beam_width])

        # Return best hypothesis
        if not beam:
            return []

        best = max(
            beam.values(),
            key=lambda h: h.total_score(self.lm_weight, self.length_bonus),
        )
        return best.tokens

    def decode_batch(
        self,
        log_probs: np.ndarray,
        lengths: np.ndarray | None = None,
    ) -> list[list[int]]:
        """Decode a batch of utterances.

        Args:
            log_probs: (batch, time, vocab) log probabilities
            lengths: (batch,) valid lengths

        Returns:
            List of decoded token sequences
        """
        batch_size = log_probs.shape[0]
        results = []

        for i in range(batch_size):
            length = int(lengths[i]) if lengths is not None else None
            tokens = self.decode(log_probs[i], length)
            results.append(tokens)

        return results

    def decode_to_string(
        self,
        log_probs: np.ndarray,
        lengths: np.ndarray | None = None,
    ) -> list[str]:
        """Decode to text strings.

        Args:
            log_probs: (batch, time, vocab) or (time, vocab)

        Returns:
            List of decoded text strings
        """
        if log_probs.ndim == 2:
            tokens = self.decode(log_probs, lengths)
            return [self._tokens_to_string(tokens)]

        token_seqs = self.decode_batch(log_probs, lengths)
        return [self._tokens_to_string(t) for t in token_seqs]

    def _tokens_to_string(self, tokens: list[int]) -> str:
        if not self.idx_to_char:
            return " ".join(str(t) for t in tokens)
        return "".join(self.idx_to_char.get(t, "?") for t in tokens)
