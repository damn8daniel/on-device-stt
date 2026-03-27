"""Mel spectrogram extraction implemented from scratch using FFT.

This module does NOT wrap torchaudio.transforms — every step (windowing, FFT,
mel filterbank creation, log compression) is built from NumPy/SciPy primitives.
"""

from __future__ import annotations

import numpy as np
import torch


def _hz_to_mel(hz: float) -> float:
    """Convert frequency in Hz to mel scale (HTK formula)."""
    return 2595.0 * np.log10(1.0 + hz / 700.0)


def _mel_to_hz(mel: float) -> float:
    """Convert mel scale back to Hz."""
    return 700.0 * (10.0 ** (mel / 2595.0) - 1.0)


def create_mel_filterbank(
    n_fft: int,
    n_mels: int,
    sample_rate: int,
    fmin: float = 0.0,
    fmax: float | None = None,
) -> np.ndarray:
    """Create a mel-scale filterbank matrix from scratch.

    Returns:
        filterbank: ndarray of shape (n_mels, n_fft // 2 + 1)
    """
    if fmax is None:
        fmax = sample_rate / 2.0

    n_freqs = n_fft // 2 + 1

    # Mel-spaced center frequencies
    mel_min = _hz_to_mel(fmin)
    mel_max = _hz_to_mel(fmax)
    mel_points = np.linspace(mel_min, mel_max, n_mels + 2)
    hz_points = np.array([_mel_to_hz(m) for m in mel_points])

    # Convert Hz points to FFT bin indices
    bin_indices = np.floor((n_fft + 1) * hz_points / sample_rate).astype(int)

    # Frequency axis for FFT bins
    fft_freqs = np.linspace(0, sample_rate / 2.0, n_freqs)

    filterbank = np.zeros((n_mels, n_freqs), dtype=np.float32)

    for i in range(n_mels):
        f_left = hz_points[i]
        f_center = hz_points[i + 1]
        f_right = hz_points[i + 2]

        # Rising slope: from f_left to f_center
        rising = (fft_freqs - f_left) / max(f_center - f_left, 1e-10)
        # Falling slope: from f_center to f_right
        falling = (f_right - fft_freqs) / max(f_right - f_center, 1e-10)

        filterbank[i] = np.maximum(0.0, np.minimum(rising, falling))

    return filterbank


def _hann_window(length: int) -> np.ndarray:
    """Create a Hann window from scratch."""
    n = np.arange(length)
    return (0.5 * (1.0 - np.cos(2.0 * np.pi * n / (length - 1)))).astype(np.float32)


def stft_from_scratch(
    signal: np.ndarray,
    n_fft: int,
    hop_length: int,
    win_length: int,
) -> np.ndarray:
    """Compute the Short-Time Fourier Transform from scratch.

    Uses np.fft.rfft for the FFT computation, but framing and windowing
    are implemented manually.

    Args:
        signal: 1-D float32 array
        n_fft: FFT size
        hop_length: hop between frames
        win_length: analysis window length

    Returns:
        Complex spectrogram of shape (n_frames, n_fft // 2 + 1)
    """
    # Pad signal so we don't lose the end
    pad_length = n_fft // 2
    signal = np.pad(signal, (pad_length, pad_length), mode="reflect")

    window = _hann_window(win_length)

    # Zero-pad window to n_fft if needed
    if win_length < n_fft:
        pad_left = (n_fft - win_length) // 2
        pad_right = n_fft - win_length - pad_left
        window = np.pad(window, (pad_left, pad_right))

    num_frames = 1 + (len(signal) - n_fft) // hop_length
    frames = np.zeros((num_frames, n_fft), dtype=np.float32)

    for i in range(num_frames):
        start = i * hop_length
        frames[i] = signal[start : start + n_fft] * window

    # Apply FFT to each frame
    spectrogram = np.fft.rfft(frames, n=n_fft, axis=1)
    return spectrogram


def compute_mel_spectrogram(
    waveform: np.ndarray,
    sample_rate: int = 16000,
    n_fft: int = 512,
    hop_length: int = 160,
    win_length: int = 400,
    n_mels: int = 80,
    fmin: float = 0.0,
    fmax: float = 8000.0,
    log_offset: float = 1e-6,
) -> np.ndarray:
    """Compute log-mel spectrogram entirely from scratch.

    Pipeline: signal -> framing -> windowing -> FFT -> power spectrum
              -> mel filterbank -> log compression

    Args:
        waveform: 1-D float32 numpy array
        sample_rate: audio sample rate
        n_fft: FFT size
        hop_length: samples between frames
        win_length: window length in samples
        n_mels: number of mel bands
        fmin: minimum frequency for mel filterbank
        fmax: maximum frequency for mel filterbank
        log_offset: small constant to avoid log(0)

    Returns:
        log_mel: ndarray of shape (n_mels, n_frames)
    """
    # Step 1: STFT
    spec = stft_from_scratch(waveform, n_fft, hop_length, win_length)

    # Step 2: Power spectrum
    power_spec = np.abs(spec) ** 2  # (n_frames, n_fft//2+1)

    # Step 3: Mel filterbank
    mel_fb = create_mel_filterbank(n_fft, n_mels, sample_rate, fmin, fmax)

    # Step 4: Apply mel filterbank
    mel_spec = power_spec @ mel_fb.T  # (n_frames, n_mels)

    # Step 5: Log compression
    log_mel = np.log(mel_spec + log_offset)

    # Transpose to (n_mels, n_frames) — standard convention
    return log_mel.T.astype(np.float32)


class MelSpectrogramExtractor:
    """Stateful mel spectrogram extractor with caching of filterbank.

    All computation is from scratch — no torchaudio wrappers.
    """

    def __init__(
        self,
        sample_rate: int = 16000,
        n_fft: int = 512,
        hop_length: int = 160,
        win_length: int = 400,
        n_mels: int = 80,
        fmin: float = 0.0,
        fmax: float = 8000.0,
        log_offset: float = 1e-6,
        normalize: bool = True,
    ):
        self.sample_rate = sample_rate
        self.n_fft = n_fft
        self.hop_length = hop_length
        self.win_length = win_length
        self.n_mels = n_mels
        self.fmin = fmin
        self.fmax = fmax
        self.log_offset = log_offset
        self.normalize = normalize

        # Pre-compute filterbank and window
        self._mel_fb = create_mel_filterbank(n_fft, n_mels, sample_rate, fmin, fmax)
        self._window = _hann_window(win_length)
        if win_length < n_fft:
            pad_left = (n_fft - win_length) // 2
            pad_right = n_fft - win_length - pad_left
            self._window = np.pad(self._window, (pad_left, pad_right))

    def __call__(self, waveform: np.ndarray | torch.Tensor) -> torch.Tensor:
        """Extract log-mel spectrogram features.

        Args:
            waveform: 1-D array or tensor of audio samples

        Returns:
            Tensor of shape (n_mels, n_frames)
        """
        if isinstance(waveform, torch.Tensor):
            waveform = waveform.numpy()

        if waveform.ndim > 1:
            waveform = waveform.squeeze()

        features = compute_mel_spectrogram(
            waveform,
            self.sample_rate,
            self.n_fft,
            self.hop_length,
            self.win_length,
            self.n_mels,
            self.fmin,
            self.fmax,
            self.log_offset,
        )

        if self.normalize:
            mean = features.mean()
            std = features.std()
            features = (features - mean) / (std + 1e-8)

        return torch.from_numpy(features)

    def extract_streaming(self, chunk: np.ndarray, state: dict | None = None) -> tuple[torch.Tensor, dict]:
        """Extract features from a streaming audio chunk with overlap handling.

        Args:
            chunk: audio samples for this chunk
            state: previous state dict (contains leftover samples)

        Returns:
            (features, new_state)
        """
        if state is None:
            state = {"buffer": np.array([], dtype=np.float32)}

        # Prepend leftover from previous chunk
        audio = np.concatenate([state["buffer"], chunk])

        # Compute features
        features = self(audio)

        # Save leftover samples that didn't fill a complete frame
        n_frames = features.shape[1]
        consumed = n_frames * self.hop_length
        leftover = audio[consumed:]

        new_state = {"buffer": leftover}
        return features, new_state
