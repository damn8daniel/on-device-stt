#!/usr/bin/env python3
"""Example: transcribe an audio file using the on-device STT engine.

Usage:
    python examples/transcribe_file.py path/to/audio.wav
    python examples/transcribe_file.py path/to/audio.wav --beam --beam-width 10

If no audio file is given, generates synthetic audio for demonstration.
"""

from __future__ import annotations

import argparse
import sys
import time

import numpy as np
import torch

from stt.audio.features import MelSpectrogramExtractor
from stt.audio.vad import VoiceActivityDetector
from stt.models.ctc import CTCModel
from stt.training.tokenizer import CharTokenizer
from stt.decoders.greedy import GreedyDecoder
from stt.decoders.beam_search import BeamSearchDecoder
from stt.evaluation.metrics import RTFTimer


def transcribe(
    audio_path: str | None = None,
    use_beam: bool = False,
    beam_width: int = 10,
) -> None:
    """Run transcription pipeline."""
    sr = 16000

    # Load or generate audio
    if audio_path:
        from stt.audio.io import load_audio
        print(f"Loading: {audio_path}")
        waveform, sr = load_audio(audio_path)
    else:
        print("No audio file provided, generating synthetic audio...")
        duration = 3.0
        t = np.linspace(0, duration, int(sr * duration), dtype=np.float32)
        waveform = 0.3 * np.sin(2 * np.pi * 440 * t) + 0.05 * np.random.randn(len(t)).astype(np.float32)

    audio_duration = len(waveform) / sr
    print(f"Audio: {audio_duration:.2f}s, {sr} Hz, {len(waveform)} samples")

    # Voice activity detection
    vad = VoiceActivityDetector(sample_rate=sr)
    segments = vad.detect(waveform)
    print(f"VAD detected {len(segments)} speech segment(s)")

    # Feature extraction (from scratch)
    extractor = MelSpectrogramExtractor(sample_rate=sr)
    features = extractor(waveform)
    print(f"Features: {features.shape} (mels x frames)")

    # Tokenizer
    tokenizer = CharTokenizer(languages=["en", "ru"])

    # Model (small demo, untrained)
    model = CTCModel(
        input_dim=80, encoder_dim=64, num_heads=4, num_layers=2,
        feed_forward_dim=256, conv_kernel_size=15,
        vocab_size=tokenizer.vocab_size,
    )
    model.eval()
    print(f"Model: {model.num_parameters:,} parameters")

    # Inference
    features_batch = features.unsqueeze(0)

    with RTFTimer(audio_duration) as timer:
        with torch.no_grad():
            log_probs, lengths = model(features_batch)

            if use_beam:
                decoder = BeamSearchDecoder(
                    blank_id=0, beam_width=beam_width,
                    idx_to_char=tokenizer.idx_to_char,
                )
                tokens = decoder.decode(log_probs.cpu().numpy()[0])
            else:
                greedy = GreedyDecoder(blank_id=0, idx_to_char=tokenizer.idx_to_char)
                tokens = greedy.decode(log_probs)[0]

    text = tokenizer.decode(tokens)

    print(f"\n{'='*50}")
    print(f"Decoder: {'beam search (width={})'.format(beam_width) if use_beam else 'greedy'}")
    print(f"Transcription: {text!r}")
    print(f"Tokens: {len(tokens)}")
    print(f"RTF: {timer.rtf:.4f} ({'faster' if timer.rtf < 1 else 'slower'} than real-time)")
    print(f"Latency: {timer.elapsed*1000:.1f} ms")
    print(f"{'='*50}")
    print("\nNote: Output is random because the model is untrained.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("audio", nargs="?", default=None)
    parser.add_argument("--beam", action="store_true")
    parser.add_argument("--beam-width", type=int, default=10)
    args = parser.parse_args()

    transcribe(args.audio, args.beam, args.beam_width)
