"""Audio augmentation: SpecAugment and speed perturbation.

Implements data augmentation techniques for robust ASR training:
- SpecAugment (frequency masking + time masking on spectrograms)
- Speed perturbation (time-stretch without pitch change)
"""

from __future__ import annotations

import random

import numpy as np
import torch


def speed_perturb(
    waveform: np.ndarray,
    sample_rate: int,
    factor: float | None = None,
    factors: list[float] | None = None,
) -> tuple[np.ndarray, int]:
    """Apply speed perturbation by resampling.

    Changes the speed (and pitch) of audio by the given factor.
    factor > 1.0 = faster, factor < 1.0 = slower.

    Args:
        waveform: 1-D audio signal
        sample_rate: original sample rate
        factor: speed factor (if None, randomly chosen from factors)
        factors: list of possible speed factors

    Returns:
        (perturbed_waveform, sample_rate)
    """
    if factors is None:
        factors = [0.9, 1.0, 1.1]

    if factor is None:
        factor = random.choice(factors)

    if factor == 1.0:
        return waveform, sample_rate

    from scipy.signal import resample_poly
    from math import gcd

    # Speed perturbation via resampling:
    # To speed up by factor f, we resample from sr to sr/f, then pretend it's sr
    # Equivalently: resample by ratio 1/f
    # Use rational approximation for resample_poly
    factor_num = int(round(factor * 1000))
    factor_den = 1000
    g = gcd(factor_num, factor_den)
    up = factor_den // g
    down = factor_num // g

    perturbed = resample_poly(waveform, up, down).astype(np.float32)
    return perturbed, sample_rate


class SpecAugment:
    """SpecAugment: frequency and time masking on spectrograms.

    Reference: Park et al., "SpecAugment: A Simple Data Augmentation Method
    for Automatic Speech Recognition", 2019.

    Applies:
    - Frequency masking: mask random contiguous frequency bands
    - Time masking: mask random contiguous time steps
    """

    def __init__(
        self,
        freq_mask_param: int = 27,
        time_mask_param: int = 100,
        num_freq_masks: int = 2,
        num_time_masks: int = 2,
    ):
        self.freq_mask_param = freq_mask_param
        self.time_mask_param = time_mask_param
        self.num_freq_masks = num_freq_masks
        self.num_time_masks = num_time_masks

    def __call__(self, spectrogram: torch.Tensor) -> torch.Tensor:
        """Apply SpecAugment to a spectrogram.

        Args:
            spectrogram: tensor of shape (n_mels, n_frames) or (batch, n_mels, n_frames)

        Returns:
            Augmented spectrogram (same shape)
        """
        if spectrogram.dim() == 2:
            return self._augment_single(spectrogram.clone())
        elif spectrogram.dim() == 3:
            result = spectrogram.clone()
            for i in range(result.shape[0]):
                result[i] = self._augment_single(result[i])
            return result
        else:
            raise ValueError(f"Expected 2D or 3D tensor, got {spectrogram.dim()}D")

    def _augment_single(self, spec: torch.Tensor) -> torch.Tensor:
        """Apply augmentation to a single (n_mels, n_frames) spectrogram."""
        n_mels, n_frames = spec.shape

        # Frequency masking
        for _ in range(self.num_freq_masks):
            f = random.randint(0, min(self.freq_mask_param, n_mels - 1))
            f0 = random.randint(0, n_mels - f)
            spec[f0 : f0 + f, :] = 0.0

        # Time masking
        for _ in range(self.num_time_masks):
            t = random.randint(0, min(self.time_mask_param, n_frames - 1))
            t0 = random.randint(0, n_frames - t)
            spec[:, t0 : t0 + t] = 0.0

        return spec


def add_noise(
    waveform: np.ndarray,
    noise: np.ndarray,
    snr_db: float = 10.0,
) -> np.ndarray:
    """Mix signal with noise at a given SNR.

    Args:
        waveform: clean audio signal
        noise: noise signal (will be repeated/trimmed to match length)
        snr_db: desired signal-to-noise ratio in dB

    Returns:
        Noisy waveform
    """
    # Adjust noise length
    if len(noise) < len(waveform):
        repeats = int(np.ceil(len(waveform) / len(noise)))
        noise = np.tile(noise, repeats)
    noise = noise[: len(waveform)]

    # Compute powers
    signal_power = np.mean(waveform ** 2)
    noise_power = np.mean(noise ** 2)

    if noise_power == 0:
        return waveform

    # Scale noise to desired SNR
    snr_linear = 10 ** (snr_db / 10)
    scale = np.sqrt(signal_power / (snr_linear * noise_power))

    return (waveform + scale * noise).astype(np.float32)
