#!/usr/bin/env python3
"""Example: streaming (chunk-by-chunk) transcription.

Simulates real-time audio processing by splitting audio into chunks
and decoding incrementally.

Usage:
    python examples/streaming_demo.py [path/to/audio.wav]
"""

from __future__ import annotations

import argparse
import time

import numpy as np
import torch

from stt.audio.features import MelSpectrogramExtractor
from stt.models.ctc import CTCModel
from stt.training.tokenizer import CharTokenizer
from stt.decoders.greedy import GreedyDecoder


def streaming_demo(audio_path: str | None = None, chunk_ms: int = 640) -> None:
    """Demonstrate streaming transcription."""
    sr = 16000

    if audio_path:
        from stt.audio.io import load_audio
        waveform, sr = load_audio(audio_path)
        print(f"Loaded: {audio_path} ({len(waveform)/sr:.2f}s)")
    else:
        duration = 5.0
        t = np.linspace(0, duration, int(sr * duration), dtype=np.float32)
        waveform = (
            0.3 * np.sin(2 * np.pi * 440 * t)
            + 0.1 * np.sin(2 * np.pi * 880 * t)
            + 0.05 * np.random.randn(len(t)).astype(np.float32)
        )
        print(f"Synthetic audio: {duration}s")

    # Setup
    tokenizer = CharTokenizer(languages=["en", "ru"])
    extractor = MelSpectrogramExtractor(sample_rate=sr)
    model = CTCModel(
        input_dim=80, encoder_dim=64, num_heads=4, num_layers=2,
        feed_forward_dim=256, conv_kernel_size=15,
        vocab_size=tokenizer.vocab_size,
    )
    model.eval()
    decoder = GreedyDecoder(blank_id=0, idx_to_char=tokenizer.idx_to_char)

    chunk_samples = int(chunk_ms * sr / 1000)
    n_chunks = (len(waveform) + chunk_samples - 1) // chunk_samples

    print(f"\nStreaming config:")
    print(f"  Chunk size: {chunk_ms}ms ({chunk_samples} samples)")
    print(f"  Total chunks: {n_chunks}")
    print(f"  Model params: {model.num_parameters:,}")
    print(f"\n--- Streaming output ---")

    extractor_state = None
    decoder_state = None
    full_tokens = []
    total_latency = 0.0

    for i in range(n_chunks):
        start_idx = i * chunk_samples
        chunk = waveform[start_idx : start_idx + chunk_samples]

        if len(chunk) < chunk_samples // 4:
            break

        t_start = time.perf_counter()

        # Extract features for this chunk
        features, extractor_state = extractor.extract_streaming(chunk, extractor_state)

        if features.shape[1] == 0:
            continue

        # Model inference
        with torch.no_grad():
            log_probs, _ = model(features.unsqueeze(0))
            log_probs_np = log_probs.cpu().numpy()[0]

        # Streaming decode
        new_tokens, decoder_state = decoder.decode_streaming(log_probs_np, decoder_state)

        t_end = time.perf_counter()
        latency = (t_end - t_start) * 1000
        total_latency += latency

        if new_tokens:
            full_tokens.extend(new_tokens)
            text = tokenizer.decode(new_tokens)
            print(f"  [chunk {i+1:3d}] +{latency:6.1f}ms | {text}", flush=True)

    full_text = tokenizer.decode(full_tokens)
    avg_latency = total_latency / max(n_chunks, 1)
    audio_duration = len(waveform) / sr

    print(f"\n--- Summary ---")
    print(f"Full transcription: {full_text!r}")
    print(f"Total tokens: {len(full_tokens)}")
    print(f"Avg chunk latency: {avg_latency:.1f}ms")
    print(f"Total processing: {total_latency:.0f}ms")
    print(f"RTF: {total_latency/1000/audio_duration:.3f}")
    print(f"\nNote: Output is random (untrained model).")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("audio", nargs="?", default=None)
    parser.add_argument("--chunk-ms", type=int, default=640)
    args = parser.parse_args()

    streaming_demo(args.audio, args.chunk_ms)
