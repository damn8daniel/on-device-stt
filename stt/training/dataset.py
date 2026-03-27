"""Audio dataset for ASR training.

Handles loading audio files, extracting features, and preparing
batches for CTC training. Supports common ASR dataset formats.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import Dataset

from stt.audio.features import MelSpectrogramExtractor
from stt.audio.io import load_audio
from stt.audio.augmentation import SpecAugment, speed_perturb
from stt.training.tokenizer import CharTokenizer


class SpeechDataset(Dataset):
    """Speech dataset for CTC-based ASR training.

    Expects a manifest file (JSON lines) with format:
        {"audio_path": "path/to/audio.wav", "text": "transcription"}

    Args:
        manifest_path: path to manifest file
        tokenizer: character tokenizer
        feature_extractor: mel spectrogram extractor
        augment: whether to apply augmentation
        max_duration: maximum audio duration in seconds (skip longer)
        speed_perturb_factors: speed perturbation factors (None = no perturb)
    """

    def __init__(
        self,
        manifest_path: str | Path,
        tokenizer: CharTokenizer,
        feature_extractor: MelSpectrogramExtractor | None = None,
        augment: bool = False,
        max_duration: float = 30.0,
        speed_perturb_factors: list[float] | None = None,
    ):
        self.tokenizer = tokenizer
        self.feature_extractor = feature_extractor or MelSpectrogramExtractor()
        self.augment = augment
        self.max_duration = max_duration
        self.speed_perturb_factors = speed_perturb_factors

        self.spec_augment = SpecAugment() if augment else None

        # Load manifest
        self.samples = self._load_manifest(manifest_path)

    def _load_manifest(self, path: str | Path) -> list[dict]:
        """Load manifest file (JSON lines format)."""
        samples = []
        path = Path(path)

        if not path.exists():
            return samples

        with open(path, encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                entry = json.loads(line)
                samples.append(entry)

        return samples

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, idx: int) -> dict:
        """Get a single training sample.

        Returns:
            Dict with keys: features, feature_length, tokens, token_length
        """
        sample = self.samples[idx]
        audio_path = sample["audio_path"]
        text = sample["text"]

        # Load audio
        waveform, sr = load_audio(audio_path, target_sr=self.feature_extractor.sample_rate)

        # Speed perturbation
        if self.augment and self.speed_perturb_factors:
            waveform, sr = speed_perturb(
                waveform, sr, factors=self.speed_perturb_factors
            )

        # Extract features
        features = self.feature_extractor(waveform)  # (n_mels, n_frames)

        # SpecAugment
        if self.augment and self.spec_augment is not None:
            features = self.spec_augment(features)

        # Tokenize text
        tokens = self.tokenizer.encode(text)

        return {
            "features": features,
            "feature_length": features.shape[1],
            "tokens": torch.tensor(tokens, dtype=torch.long),
            "token_length": len(tokens),
        }


def collate_fn(batch: list[dict]) -> dict:
    """Collate function for DataLoader — pads features and tokens to max length.

    Args:
        batch: list of sample dicts from SpeechDataset

    Returns:
        Batched dict with padded tensors and lengths
    """
    # Find max lengths
    max_feat_len = max(s["feature_length"] for s in batch)
    max_tok_len = max(s["token_length"] for s in batch)
    n_mels = batch[0]["features"].shape[0]
    batch_size = len(batch)

    # Pad features
    features = torch.zeros(batch_size, n_mels, max_feat_len)
    feature_lengths = torch.zeros(batch_size, dtype=torch.long)
    tokens = torch.zeros(batch_size, max_tok_len, dtype=torch.long)
    token_lengths = torch.zeros(batch_size, dtype=torch.long)

    for i, sample in enumerate(batch):
        feat_len = sample["feature_length"]
        tok_len = sample["token_length"]

        features[i, :, :feat_len] = sample["features"]
        feature_lengths[i] = feat_len
        tokens[i, :tok_len] = sample["tokens"]
        token_lengths[i] = tok_len

    return {
        "features": features,
        "feature_lengths": feature_lengths,
        "tokens": tokens,
        "token_lengths": token_lengths,
    }
