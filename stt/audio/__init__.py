"""Audio processing pipeline: I/O, feature extraction, VAD, augmentation."""

from stt.audio.features import MelSpectrogramExtractor
from stt.audio.io import load_audio, resample
from stt.audio.vad import VoiceActivityDetector
from stt.audio.augmentation import SpecAugment, speed_perturb

__all__ = [
    "MelSpectrogramExtractor",
    "load_audio",
    "resample",
    "VoiceActivityDetector",
    "SpecAugment",
    "speed_perturb",
]
