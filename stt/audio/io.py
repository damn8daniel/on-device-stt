"""Audio I/O: loading WAV/MP3 files and resampling."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import torch


def load_audio(
    path: str | Path,
    target_sr: int = 16000,
    mono: bool = True,
) -> tuple[np.ndarray, int]:
    """Load an audio file and return (waveform, sample_rate).

    Supports WAV, MP3, FLAC, OGG via soundfile/librosa.
    Returns float32 numpy array normalised to [-1, 1].
    """
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(f"Audio file not found: {path}")

    suffix = path.suffix.lower()

    if suffix in (".wav", ".flac", ".ogg"):
        import soundfile as sf

        waveform, sr = sf.read(str(path), dtype="float32", always_2d=True)
        # soundfile returns (samples, channels)
        if mono and waveform.shape[1] > 1:
            waveform = waveform.mean(axis=1, keepdims=True)
        waveform = waveform[:, 0]  # flatten to 1-D
    elif suffix == ".mp3":
        import librosa

        waveform, sr = librosa.load(str(path), sr=None, mono=mono)
    else:
        # Try soundfile as fallback
        import soundfile as sf

        waveform, sr = sf.read(str(path), dtype="float32")
        if mono and waveform.ndim > 1:
            waveform = waveform.mean(axis=1)
        sr = sr

    if sr != target_sr:
        waveform = resample(waveform, sr, target_sr)

    return waveform, target_sr


def resample(waveform: np.ndarray, orig_sr: int, target_sr: int) -> np.ndarray:
    """Resample audio using sinc interpolation (polyphase).

    Uses scipy's resample_poly for high-quality rational resampling.
    """
    if orig_sr == target_sr:
        return waveform

    from math import gcd

    from scipy.signal import resample_poly

    g = gcd(orig_sr, target_sr)
    up = target_sr // g
    down = orig_sr // g

    resampled = resample_poly(waveform, up, down).astype(np.float32)
    return resampled


def load_audio_tensor(
    path: str | Path,
    target_sr: int = 16000,
) -> tuple[torch.Tensor, int]:
    """Load audio and return as a PyTorch tensor of shape (1, T)."""
    waveform, sr = load_audio(path, target_sr=target_sr, mono=True)
    tensor = torch.from_numpy(waveform).unsqueeze(0)  # (1, T)
    return tensor, sr
