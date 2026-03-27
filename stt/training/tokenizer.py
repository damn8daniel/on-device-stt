"""Character and BPE tokenizer for multilingual ASR.

Supports both English and Russian character sets.
Blank token (id=0) is reserved for CTC.
"""

from __future__ import annotations

import json
from pathlib import Path


# Default character vocabularies
ENGLISH_CHARS = " abcdefghijklmnopqrstuvwxyz'"
RUSSIAN_CHARS = " абвгдеёжзийклмнопрстуфхцчшщъыьэюя"
SPECIAL_TOKENS = ["<blank>", "<unk>", "<space>"]


class CharTokenizer:
    """Character-level tokenizer for ASR.

    Maps characters to integer IDs and back. Supports multilingual
    vocabularies (English + Russian).

    Token 0 is always <blank> (CTC blank).

    Args:
        languages: list of language codes to include ("en", "ru")
        extra_chars: additional characters to add to vocabulary
    """

    def __init__(
        self,
        languages: list[str] | None = None,
        extra_chars: str = "",
    ):
        if languages is None:
            languages = ["en", "ru"]

        self.char_to_idx: dict[str, int] = {}
        self.idx_to_char: dict[int, str] = {}

        # Build vocabulary
        self._build_vocab(languages, extra_chars)

    def _build_vocab(self, languages: list[str], extra_chars: str) -> None:
        """Build character vocabulary from language specifications."""
        # Special tokens first
        idx = 0
        for token in SPECIAL_TOKENS:
            self.char_to_idx[token] = idx
            self.idx_to_char[idx] = token
            idx += 1

        # Language-specific characters
        chars = set()
        for lang in languages:
            if lang == "en":
                chars.update(ENGLISH_CHARS)
            elif lang == "ru":
                chars.update(RUSSIAN_CHARS)

        # Extra characters
        chars.update(extra_chars)

        # Sort for deterministic ordering
        for ch in sorted(chars):
            if ch == " ":
                # Space is already <space>
                self.char_to_idx[ch] = self.char_to_idx["<space>"]
                continue
            if ch not in self.char_to_idx:
                self.char_to_idx[ch] = idx
                self.idx_to_char[idx] = ch
                idx += 1

        self._vocab_size = idx

    @property
    def vocab_size(self) -> int:
        """Total vocabulary size including special tokens."""
        return self._vocab_size

    @property
    def blank_id(self) -> int:
        return self.char_to_idx["<blank>"]

    @property
    def unk_id(self) -> int:
        return self.char_to_idx["<unk>"]

    def encode(self, text: str) -> list[int]:
        """Convert text to token IDs.

        Args:
            text: input text string (will be lowercased)

        Returns:
            List of integer token IDs
        """
        text = text.lower().strip()
        tokens = []
        for ch in text:
            if ch == " ":
                tokens.append(self.char_to_idx["<space>"])
            elif ch in self.char_to_idx:
                tokens.append(self.char_to_idx[ch])
            else:
                tokens.append(self.unk_id)
        return tokens

    def decode(self, token_ids: list[int]) -> str:
        """Convert token IDs back to text.

        Args:
            token_ids: list of integer token IDs

        Returns:
            Decoded text string
        """
        chars = []
        for idx in token_ids:
            if idx == self.blank_id:
                continue
            token = self.idx_to_char.get(idx, "")
            if token == "<space>":
                chars.append(" ")
            elif token == "<unk>":
                chars.append("?")
            elif token.startswith("<"):
                continue  # skip other special tokens
            else:
                chars.append(token)
        return "".join(chars)

    def save(self, path: str | Path) -> None:
        """Save tokenizer vocabulary to JSON file."""
        data = {
            "char_to_idx": self.char_to_idx,
            "idx_to_char": {str(k): v for k, v in self.idx_to_char.items()},
        }
        with open(path, "w", encoding="utf-8") as f:
            json.dump(data, f, ensure_ascii=False, indent=2)

    @classmethod
    def load(cls, path: str | Path) -> CharTokenizer:
        """Load tokenizer from JSON file."""
        with open(path, encoding="utf-8") as f:
            data = json.load(f)

        tokenizer = cls.__new__(cls)
        tokenizer.char_to_idx = data["char_to_idx"]
        tokenizer.idx_to_char = {int(k): v for k, v in data["idx_to_char"].items()}
        tokenizer._vocab_size = max(tokenizer.idx_to_char.keys()) + 1
        return tokenizer
