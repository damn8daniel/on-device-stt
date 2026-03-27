"""Tests for mel spectrogram extraction (from scratch)."""

import numpy as np
import pytest
import torch

from stt.audio.features import (
    MelSpectrogramExtractor,
    compute_mel_spectrogram,
    create_mel_filterbank,
    stft_from_scratch,
    _hz_to_mel,
    _mel_to_hz,
    _hann_window,
)


class TestMelConversions:
    def test_hz_to_mel_roundtrip(self):
        for hz in [0, 100, 440, 1000, 4000, 8000]:
            mel = _hz_to_mel(hz)
            recovered = _mel_to_hz(mel)
            assert abs(recovered - hz) < 1e-6, f"Roundtrip failed for {hz} Hz"

    def test_mel_is_monotonic(self):
        freqs = [0, 100, 500, 1000, 2000, 4000, 8000]
        mels = [_hz_to_mel(f) for f in freqs]
        for i in range(1, len(mels)):
            assert mels[i] > mels[i - 1]


class TestHannWindow:
    def test_shape(self):
        w = _hann_window(400)
        assert w.shape == (400,)

    def test_endpoints_near_zero(self):
        w = _hann_window(400)
        assert w[0] < 1e-6
        assert w[-1] < 1e-6

    def test_peak_at_center(self):
        w = _hann_window(400)
        center = len(w) // 2
        assert abs(w[center] - 1.0) < 0.01


class TestSTFT:
    def test_output_shape(self):
        signal = np.random.randn(16000).astype(np.float32)
        spec = stft_from_scratch(signal, n_fft=512, hop_length=160, win_length=400)
        assert spec.ndim == 2
        assert spec.shape[1] == 257  # n_fft // 2 + 1

    def test_complex_output(self):
        signal = np.random.randn(16000).astype(np.float32)
        spec = stft_from_scratch(signal, n_fft=512, hop_length=160, win_length=400)
        assert np.iscomplexobj(spec)


class TestMelFilterbank:
    def test_shape(self):
        fb = create_mel_filterbank(512, 80, 16000, 0.0, 8000.0)
        assert fb.shape == (80, 257)

    def test_non_negative(self):
        fb = create_mel_filterbank(512, 80, 16000)
        assert np.all(fb >= 0)

    def test_sum_reasonable(self):
        fb = create_mel_filterbank(512, 80, 16000)
        # Each mel bin should have non-zero energy
        bin_sums = fb.sum(axis=1)
        assert np.all(bin_sums > 0)


class TestMelSpectrogram:
    def test_output_shape(self):
        signal = np.random.randn(16000).astype(np.float32)
        mel = compute_mel_spectrogram(signal, n_mels=80)
        assert mel.shape[0] == 80
        assert mel.shape[1] > 0

    def test_different_lengths(self):
        for n_samples in [8000, 16000, 32000]:
            signal = np.random.randn(n_samples).astype(np.float32)
            mel = compute_mel_spectrogram(signal)
            assert mel.shape[0] == 80


class TestMelSpectrogramExtractor:
    def test_numpy_input(self):
        ext = MelSpectrogramExtractor()
        signal = np.random.randn(16000).astype(np.float32)
        features = ext(signal)
        assert isinstance(features, torch.Tensor)
        assert features.shape[0] == 80

    def test_tensor_input(self):
        ext = MelSpectrogramExtractor()
        signal = torch.randn(16000)
        features = ext(signal)
        assert features.shape[0] == 80

    def test_normalized(self):
        ext = MelSpectrogramExtractor(normalize=True)
        signal = np.random.randn(16000).astype(np.float32)
        features = ext(signal)
        # After normalization, mean should be near 0
        assert abs(features.mean().item()) < 0.1

    def test_streaming(self):
        ext = MelSpectrogramExtractor()
        signal = np.random.randn(16000).astype(np.float32)
        chunk_size = 4000
        state = None
        all_features = []

        for start in range(0, len(signal), chunk_size):
            chunk = signal[start : start + chunk_size]
            features, state = ext.extract_streaming(chunk, state)
            if features.shape[1] > 0:
                all_features.append(features)

        assert len(all_features) > 0
