"""Voice Activity Detection using energy and zero-crossing rate.

Simple but effective energy-based VAD with zero-crossing rate as a secondary
feature. No external models required — runs entirely from signal properties.
"""

from __future__ import annotations

import numpy as np


def compute_energy(frames: np.ndarray) -> np.ndarray:
    """Compute short-time energy for each frame.

    Args:
        frames: (n_frames, frame_length) array

    Returns:
        energy: (n_frames,) normalised energy values
    """
    energy = np.sum(frames ** 2, axis=1)
    max_energy = np.max(energy)
    if max_energy > 0:
        energy = energy / max_energy
    return energy


def compute_zcr(frames: np.ndarray) -> np.ndarray:
    """Compute zero-crossing rate for each frame.

    ZCR = (1 / 2N) * sum(|sign(x[n]) - sign(x[n-1])|)

    Args:
        frames: (n_frames, frame_length) array

    Returns:
        zcr: (n_frames,) zero-crossing rates in [0, 1]
    """
    signs = np.sign(frames)
    # Difference of signs between consecutive samples
    diffs = np.abs(signs[:, 1:] - signs[:, :-1])
    zcr = np.sum(diffs, axis=1) / (2.0 * frames.shape[1])
    return zcr


def frame_signal(
    signal: np.ndarray,
    frame_length: int,
    frame_step: int,
) -> np.ndarray:
    """Split signal into overlapping frames.

    Args:
        signal: 1-D audio signal
        frame_length: samples per frame
        frame_step: samples between frame starts

    Returns:
        frames: (n_frames, frame_length)
    """
    signal_length = len(signal)
    n_frames = 1 + (signal_length - frame_length) // frame_step

    indices = (
        np.arange(frame_length)[np.newaxis, :]
        + np.arange(n_frames)[:, np.newaxis] * frame_step
    )
    frames = signal[indices]
    return frames


class VoiceActivityDetector:
    """Energy + ZCR based Voice Activity Detection.

    Decision logic:
    - A frame is speech if energy > threshold AND zcr < zcr_threshold
    - Apply minimum duration constraints to remove short spurious detections
    - Merge nearby speech segments separated by short silence
    """

    def __init__(
        self,
        sample_rate: int = 16000,
        energy_threshold: float = 0.01,
        zcr_threshold: float = 0.1,
        min_speech_duration: float = 0.25,
        min_silence_duration: float = 0.5,
        frame_length: float = 0.025,
        frame_step: float = 0.01,
    ):
        self.sample_rate = sample_rate
        self.energy_threshold = energy_threshold
        self.zcr_threshold = zcr_threshold
        self.min_speech_duration = min_speech_duration
        self.min_silence_duration = min_silence_duration
        self.frame_length_samples = int(frame_length * sample_rate)
        self.frame_step_samples = int(frame_step * sample_rate)
        self.frame_step = frame_step

    def detect(self, waveform: np.ndarray) -> list[tuple[float, float]]:
        """Detect speech segments in the waveform.

        Args:
            waveform: 1-D float32 audio signal

        Returns:
            List of (start_time, end_time) tuples in seconds
        """
        if len(waveform) < self.frame_length_samples:
            return []

        frames = frame_signal(
            waveform, self.frame_length_samples, self.frame_step_samples
        )
        energy = compute_energy(frames)
        zcr = compute_zcr(frames)

        # Frame-level speech decision
        is_speech = (energy > self.energy_threshold) & (zcr < self.zcr_threshold)

        # Convert to segments
        segments = self._frames_to_segments(is_speech)

        # Apply duration constraints
        segments = self._filter_short_segments(segments, self.min_speech_duration)
        segments = self._merge_close_segments(segments, self.min_silence_duration)

        return segments

    def get_speech_mask(self, waveform: np.ndarray) -> np.ndarray:
        """Return a boolean mask at the sample level indicating speech.

        Args:
            waveform: 1-D audio signal

        Returns:
            mask: boolean array same length as waveform
        """
        segments = self.detect(waveform)
        mask = np.zeros(len(waveform), dtype=bool)
        for start, end in segments:
            s = int(start * self.sample_rate)
            e = int(end * self.sample_rate)
            mask[s:e] = True
        return mask

    def extract_speech(self, waveform: np.ndarray) -> np.ndarray:
        """Extract only speech portions from the waveform.

        Returns concatenated speech segments.
        """
        segments = self.detect(waveform)
        if not segments:
            return np.array([], dtype=np.float32)

        parts = []
        for start, end in segments:
            s = int(start * self.sample_rate)
            e = int(end * self.sample_rate)
            parts.append(waveform[s:e])

        return np.concatenate(parts)

    def _frames_to_segments(
        self, is_speech: np.ndarray
    ) -> list[tuple[float, float]]:
        """Convert frame-level boolean array to time segments."""
        segments = []
        in_segment = False
        start = 0.0

        for i, speech in enumerate(is_speech):
            t = i * self.frame_step
            if speech and not in_segment:
                start = t
                in_segment = True
            elif not speech and in_segment:
                segments.append((start, t))
                in_segment = False

        if in_segment:
            segments.append((start, len(is_speech) * self.frame_step))

        return segments

    def _filter_short_segments(
        self, segments: list[tuple[float, float]], min_duration: float
    ) -> list[tuple[float, float]]:
        """Remove segments shorter than min_duration."""
        return [(s, e) for s, e in segments if (e - s) >= min_duration]

    def _merge_close_segments(
        self, segments: list[tuple[float, float]], min_gap: float
    ) -> list[tuple[float, float]]:
        """Merge segments separated by less than min_gap seconds."""
        if not segments:
            return []

        merged = [segments[0]]
        for start, end in segments[1:]:
            prev_start, prev_end = merged[-1]
            if start - prev_end < min_gap:
                merged[-1] = (prev_start, end)
            else:
                merged.append((start, end))

        return merged
