"""Configuration management for the STT engine."""

from __future__ import annotations

import dataclasses
from pathlib import Path
from typing import Any

import yaml


@dataclasses.dataclass
class AudioConfig:
    sample_rate: int = 16000
    n_fft: int = 512
    hop_length: int = 160
    win_length: int = 400
    n_mels: int = 80
    fmin: float = 0.0
    fmax: float = 8000.0


@dataclasses.dataclass
class VADConfig:
    energy_threshold: float = 0.01
    zcr_threshold: float = 0.1
    min_speech_duration: float = 0.25
    min_silence_duration: float = 0.5
    frame_length: float = 0.025
    frame_step: float = 0.01


@dataclasses.dataclass
class AugmentationConfig:
    speed_perturb_factors: list[float] = dataclasses.field(
        default_factory=lambda: [0.9, 1.0, 1.1]
    )
    freq_mask_param: int = 27
    time_mask_param: int = 100
    num_freq_masks: int = 2
    num_time_masks: int = 2


@dataclasses.dataclass
class EncoderConfig:
    input_dim: int = 80
    encoder_dim: int = 256
    num_heads: int = 4
    num_layers: int = 12
    feed_forward_dim: int = 1024
    conv_kernel_size: int = 31
    dropout: float = 0.1
    subsampling_factor: int = 4


@dataclasses.dataclass
class DecoderConfig:
    vocab_size: int = 128
    blank_id: int = 0
    beam_width: int = 10
    lm_weight: float = 0.3
    length_bonus: float = 0.6


@dataclasses.dataclass
class TrainingConfig:
    batch_size: int = 16
    learning_rate: float = 0.001
    warmup_steps: int = 10000
    max_epochs: int = 100
    grad_clip: float = 5.0
    accumulate_grad_batches: int = 4


@dataclasses.dataclass
class InferenceConfig:
    chunk_size_ms: int = 640
    overlap_ms: int = 160
    use_onnx: bool = False


@dataclasses.dataclass
class STTConfig:
    """Root configuration for the STT engine."""

    audio: AudioConfig = dataclasses.field(default_factory=AudioConfig)
    vad: VADConfig = dataclasses.field(default_factory=VADConfig)
    augmentation: AugmentationConfig = dataclasses.field(default_factory=AugmentationConfig)
    encoder: EncoderConfig = dataclasses.field(default_factory=EncoderConfig)
    decoder: DecoderConfig = dataclasses.field(default_factory=DecoderConfig)
    training: TrainingConfig = dataclasses.field(default_factory=TrainingConfig)
    inference: InferenceConfig = dataclasses.field(default_factory=InferenceConfig)

    @classmethod
    def from_yaml(cls, path: str | Path) -> STTConfig:
        """Load configuration from a YAML file."""
        with open(path) as f:
            raw = yaml.safe_load(f)
        return cls._from_dict(raw)

    @classmethod
    def _from_dict(cls, d: dict[str, Any]) -> STTConfig:
        audio_cfg = AudioConfig(**d.get("audio", {}))
        vad_cfg = VADConfig(**d.get("vad", {}))

        aug_raw = d.get("augmentation", {})
        spec_aug = aug_raw.pop("spec_augment", {})
        aug_cfg = AugmentationConfig(**{**aug_raw, **spec_aug})

        enc_cfg = EncoderConfig(**d.get("model", {}).get("encoder", {}))

        dec_raw = d.get("model", {}).get("decoder", {})
        dec_extra = d.get("decoder", {})
        dec_cfg = DecoderConfig(**{**dec_raw, **dec_extra})

        train_cfg = TrainingConfig(**d.get("training", {}))
        inf_cfg = InferenceConfig(**d.get("inference", {}))

        return cls(
            audio=audio_cfg,
            vad=vad_cfg,
            augmentation=aug_cfg,
            encoder=enc_cfg,
            decoder=dec_cfg,
            training=train_cfg,
            inference=inf_cfg,
        )
