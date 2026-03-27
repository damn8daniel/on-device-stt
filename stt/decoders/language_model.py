"""N-gram language model for beam search fusion.

Pure Python implementation of character/word n-gram LM with Kneser-Ney
smoothing. Used to rescore beam search hypotheses.
"""

from __future__ import annotations

import math
from collections import defaultdict


class NgramLanguageModel:
    """N-gram language model with simple backoff smoothing.

    Supports training from text corpus and scoring token sequences.
    Uses Witten-Bell smoothing for unseen n-grams.

    Args:
        order: n-gram order (2 = bigram, 3 = trigram, etc.)
        unk_penalty: log probability penalty for unknown tokens
    """

    def __init__(self, order: int = 3, unk_penalty: float = -10.0):
        self.order = order
        self.unk_penalty = unk_penalty

        # Nested dicts: ngram_counts[n][(context_tuple)] -> {token: count}
        self.ngram_counts: dict[int, dict[tuple, dict]] = {
            n: defaultdict(lambda: defaultdict(int)) for n in range(1, order + 1)
        }
        self.context_totals: dict[int, dict[tuple, int]] = {
            n: defaultdict(int) for n in range(1, order + 1)
        }
        self._trained = False

    def train(self, texts: list[str], char_level: bool = True) -> None:
        """Train the language model from text data.

        Args:
            texts: list of text strings
            char_level: if True, model characters; if False, model words
        """
        for text in texts:
            if char_level:
                tokens = list(text)
            else:
                tokens = text.split()

            # Add start/end tokens
            padded = ["<s>"] * (self.order - 1) + tokens + ["</s>"]

            for n in range(1, self.order + 1):
                for i in range(n - 1, len(padded)):
                    context = tuple(padded[i - n + 1 : i])
                    token = padded[i]
                    self.ngram_counts[n][context][token] += 1
                    self.context_totals[n][context] += 1

        self._trained = True

    def score(self, tokens: list[str]) -> float:
        """Compute log probability of a token sequence.

        Uses backoff from highest to lowest order.

        Args:
            tokens: list of tokens (characters or words)

        Returns:
            Log probability (natural log)
        """
        padded = ["<s>"] * (self.order - 1) + tokens + ["</s>"]
        log_prob = 0.0

        for i in range(self.order - 1, len(padded)):
            token = padded[i]
            token_log_prob = self._score_token(padded, i)
            log_prob += token_log_prob

        return log_prob

    def score_next(self, context: list[str], token: str) -> float:
        """Score a single next token given context.

        Args:
            context: preceding tokens
            token: token to score

        Returns:
            Log probability of token given context
        """
        padded = ["<s>"] * max(0, self.order - 1 - len(context)) + context
        padded.append(token)
        return self._score_token(padded, len(padded) - 1)

    def _score_token(self, padded: list[str], position: int) -> float:
        """Score a single token with backoff.

        Tries highest order n-gram first, backs off to lower orders.
        """
        for n in range(self.order, 0, -1):
            context_start = max(0, position - n + 1)
            context = tuple(padded[context_start:position])

            if n == 1:
                context = ()

            if context in self.ngram_counts[n]:
                counts = self.ngram_counts[n][context]
                total = self.context_totals[n][context]
                token = padded[position]

                if token in counts:
                    # Witten-Bell smoothing
                    num_seen = len(counts)
                    prob = counts[token] / (total + num_seen)
                    return math.log(max(prob, 1e-20))

        return self.unk_penalty

    def perplexity(self, tokens: list[str]) -> float:
        """Compute perplexity of a token sequence.

        Args:
            tokens: list of tokens

        Returns:
            Perplexity (lower = better)
        """
        log_prob = self.score(tokens)
        n = len(tokens) + 1  # +1 for </s>
        return math.exp(-log_prob / max(n, 1))

    def save(self, path: str) -> None:
        """Save the language model to a file."""
        import json

        data = {
            "order": self.order,
            "unk_penalty": self.unk_penalty,
            "ngram_counts": {},
            "context_totals": {},
        }

        for n in range(1, self.order + 1):
            counts_key = str(n)
            data["ngram_counts"][counts_key] = {}
            data["context_totals"][counts_key] = {}

            for context, token_counts in self.ngram_counts[n].items():
                ctx_key = "|".join(context) if context else "<empty>"
                data["ngram_counts"][counts_key][ctx_key] = dict(token_counts)
                data["context_totals"][counts_key][ctx_key] = self.context_totals[n][context]

        with open(path, "w", encoding="utf-8") as f:
            json.dump(data, f, ensure_ascii=False, indent=2)

    @classmethod
    def load(cls, path: str) -> NgramLanguageModel:
        """Load a language model from a file."""
        import json

        with open(path, encoding="utf-8") as f:
            data = json.load(f)

        lm = cls(order=data["order"], unk_penalty=data["unk_penalty"])

        for n_str, contexts in data["ngram_counts"].items():
            n = int(n_str)
            for ctx_key, token_counts in contexts.items():
                context = tuple(ctx_key.split("|")) if ctx_key != "<empty>" else ()
                for token, count in token_counts.items():
                    lm.ngram_counts[n][context][token] = count
                lm.context_totals[n][context] = data["context_totals"][n_str][ctx_key]

        lm._trained = True
        return lm
