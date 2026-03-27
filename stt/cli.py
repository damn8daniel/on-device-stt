"""Command-line interface for the on-device STT engine.

Usage:
    stt transcribe audio.wav              # Transcribe a file
    stt transcribe audio.wav --beam       # Use beam search
    stt stream                            # Stream from microphone
    stt benchmark                         # Run benchmarks
    stt export model.pt --onnx model.onnx # Export to ONNX
    stt serve --port 5000                 # Start web UI
"""

from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

import numpy as np
import torch


def create_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="stt",
        description="On-Device Speech-to-Text Engine",
    )
    subparsers = parser.add_subparsers(dest="command", help="Available commands")

    # transcribe
    p_transcribe = subparsers.add_parser("transcribe", help="Transcribe an audio file")
    p_transcribe.add_argument("audio", type=str, help="Path to audio file (WAV/MP3)")
    p_transcribe.add_argument("--model", type=str, default=None, help="Model checkpoint path")
    p_transcribe.add_argument("--onnx", type=str, default=None, help="ONNX model path")
    p_transcribe.add_argument("--beam", action="store_true", help="Use beam search decoder")
    p_transcribe.add_argument("--beam-width", type=int, default=10, help="Beam width")
    p_transcribe.add_argument("--config", type=str, default="config.yaml", help="Config file")
    p_transcribe.add_argument("--lang", type=str, default="en,ru", help="Languages (comma-separated)")

    # stream
    p_stream = subparsers.add_parser("stream", help="Stream transcription from file (simulated)")
    p_stream.add_argument("audio", type=str, help="Audio file to stream")
    p_stream.add_argument("--chunk-ms", type=int, default=640, help="Chunk size in ms")
    p_stream.add_argument("--model", type=str, default=None, help="Model checkpoint")

    # benchmark
    p_bench = subparsers.add_parser("benchmark", help="Run inference benchmarks")
    p_bench.add_argument("--model", type=str, default=None, help="Model checkpoint")
    p_bench.add_argument("--onnx", type=str, default=None, help="ONNX model path")
    p_bench.add_argument("--duration", type=float, default=5.0, help="Simulated audio duration (s)")
    p_bench.add_argument("--runs", type=int, default=30, help="Number of benchmark runs")

    # export
    p_export = subparsers.add_parser("export", help="Export model to ONNX")
    p_export.add_argument("--model", type=str, required=True, help="PyTorch model path")
    p_export.add_argument("--output", type=str, required=True, help="Output ONNX path")

    # serve
    p_serve = subparsers.add_parser("serve", help="Start web UI server")
    p_serve.add_argument("--port", type=int, default=5000, help="Server port")
    p_serve.add_argument("--host", type=str, default="127.0.0.1", help="Server host")
    p_serve.add_argument("--model", type=str, default=None, help="Model checkpoint")

    # demo
    p_demo = subparsers.add_parser("demo", help="Run demo with a random model (no training needed)")
    p_demo.add_argument("--duration", type=float, default=3.0, help="Simulated audio duration")

    return parser


def cmd_transcribe(args: argparse.Namespace) -> None:
    """Transcribe an audio file."""
    from stt.audio.io import load_audio
    from stt.audio.features import MelSpectrogramExtractor
    from stt.audio.vad import VoiceActivityDetector
    from stt.models.ctc import CTCModel
    from stt.training.tokenizer import CharTokenizer
    from stt.decoders.greedy import GreedyDecoder
    from stt.decoders.beam_search import BeamSearchDecoder
    from stt.evaluation.metrics import RTFTimer

    print(f"Loading audio: {args.audio}")
    waveform, sr = load_audio(args.audio)
    audio_duration = len(waveform) / sr
    print(f"  Duration: {audio_duration:.2f}s | Sample rate: {sr} Hz")

    # VAD
    vad = VoiceActivityDetector(sample_rate=sr)
    segments = vad.detect(waveform)
    print(f"  Speech segments: {len(segments)}")
    if segments:
        waveform = vad.extract_speech(waveform)

    # Feature extraction
    extractor = MelSpectrogramExtractor(sample_rate=sr)
    features = extractor(waveform)
    print(f"  Features: {features.shape}")

    # Tokenizer
    langs = args.lang.split(",")
    tokenizer = CharTokenizer(languages=langs)

    # Model
    model = _load_or_create_model(args.model, tokenizer.vocab_size)

    # Decode
    features_batch = features.unsqueeze(0)  # (1, n_mels, T)

    with RTFTimer(audio_duration) as timer:
        if args.beam:
            log_probs, lengths = model(features_batch)
            log_probs_np = log_probs.detach().cpu().numpy()
            decoder = BeamSearchDecoder(
                blank_id=0,
                beam_width=args.beam_width,
                idx_to_char=tokenizer.idx_to_char,
            )
            tokens = decoder.decode(log_probs_np[0])
        else:
            tokens_batch = model.greedy_decode(features_batch)
            tokens = tokens_batch[0]

    text = tokenizer.decode(tokens)
    print(f"\nTranscription: {text}")
    print(f"RTF: {timer.rtf:.3f} (< 1.0 = faster than real-time)")


def cmd_stream(args: argparse.Namespace) -> None:
    """Simulate streaming transcription."""
    from stt.audio.io import load_audio
    from stt.audio.features import MelSpectrogramExtractor
    from stt.models.ctc import CTCModel
    from stt.training.tokenizer import CharTokenizer
    from stt.decoders.greedy import GreedyDecoder

    print(f"Streaming: {args.audio}")
    waveform, sr = load_audio(args.audio)

    tokenizer = CharTokenizer()
    model = _load_or_create_model(args.model, tokenizer.vocab_size)
    model.eval()

    extractor = MelSpectrogramExtractor(sample_rate=sr)
    decoder = GreedyDecoder(blank_id=0, idx_to_char=tokenizer.idx_to_char)

    chunk_samples = int(args.chunk_ms * sr / 1000)
    state = None
    decoder_state = None
    full_text = ""

    print("\n--- Streaming output ---")
    for start in range(0, len(waveform), chunk_samples):
        chunk = waveform[start : start + chunk_samples]
        if len(chunk) < chunk_samples // 2:
            break

        features, state = extractor.extract_streaming(chunk, state)
        if features.shape[1] == 0:
            continue

        with torch.no_grad():
            log_probs, _ = model(features.unsqueeze(0))
            log_probs_np = log_probs.cpu().numpy()[0]

        new_tokens, decoder_state = decoder.decode_streaming(log_probs_np, decoder_state)
        if new_tokens:
            text = tokenizer.decode(new_tokens)
            full_text += text
            print(text, end="", flush=True)

    print(f"\n\nFull transcription: {full_text}")


def cmd_benchmark(args: argparse.Namespace) -> None:
    """Run benchmarks."""
    from stt.models.ctc import CTCModel
    from stt.quantization.benchmark import benchmark_model
    from stt.training.tokenizer import CharTokenizer

    tokenizer = CharTokenizer()
    model = _load_or_create_model(args.model, tokenizer.vocab_size)

    print(f"Benchmarking (simulated {args.duration}s audio, {args.runs} runs)...")
    print(f"Model parameters: {model.num_parameters:,}\n")

    results = benchmark_model(
        model,
        onnx_path=args.onnx,
        duration_s=args.duration,
        num_runs=args.runs,
    )

    for r in results:
        print(r)
        print()


def cmd_export(args: argparse.Namespace) -> None:
    """Export model to ONNX."""
    from stt.quantization.export_onnx import export_to_onnx, validate_onnx
    from stt.training.tokenizer import CharTokenizer

    tokenizer = CharTokenizer()
    model = _load_or_create_model(args.model, tokenizer.vocab_size)

    print(f"Exporting to ONNX: {args.output}")
    export_to_onnx(model, args.output)

    print("Validating ONNX model...")
    result = validate_onnx(model, args.output)
    print(f"  Valid: {result['valid']}")
    print(f"  Max difference: {result['max_difference']:.6f}")


def cmd_serve(args: argparse.Namespace) -> None:
    """Start Flask web UI."""
    from stt._web_app import create_app

    app = create_app(model_path=args.model)
    print(f"Starting web UI at http://{args.host}:{args.port}")
    app.run(host=args.host, port=args.port, debug=False)


def cmd_demo(args: argparse.Namespace) -> None:
    """Run a quick demo with synthetic audio."""
    from stt.audio.features import MelSpectrogramExtractor
    from stt.audio.vad import VoiceActivityDetector
    from stt.models.ctc import CTCModel
    from stt.training.tokenizer import CharTokenizer
    from stt.decoders.greedy import GreedyDecoder
    from stt.decoders.beam_search import BeamSearchDecoder
    from stt.evaluation.metrics import RTFTimer

    print("=== On-Device STT Demo ===\n")

    # Generate synthetic audio (sine wave + noise)
    sr = 16000
    duration = args.duration
    t = np.linspace(0, duration, int(sr * duration), dtype=np.float32)
    audio = 0.5 * np.sin(2 * np.pi * 440 * t) + 0.1 * np.random.randn(len(t)).astype(np.float32)

    print(f"Synthetic audio: {duration}s at {sr} Hz")

    # Feature extraction
    extractor = MelSpectrogramExtractor(sample_rate=sr)
    features = extractor(audio)
    print(f"Mel spectrogram: {features.shape} (n_mels x n_frames)")

    # VAD
    vad = VoiceActivityDetector(sample_rate=sr)
    segments = vad.detect(audio)
    print(f"VAD segments: {len(segments)}")

    # Model
    tokenizer = CharTokenizer(languages=["en", "ru"])
    print(f"Vocabulary size: {tokenizer.vocab_size}")

    model = CTCModel(
        input_dim=80, encoder_dim=64, num_heads=4, num_layers=2,
        feed_forward_dim=256, conv_kernel_size=15,
        vocab_size=tokenizer.vocab_size,
    )
    model.eval()
    print(f"Model parameters: {model.num_parameters:,}")

    # Inference
    features_batch = features.unsqueeze(0)

    with RTFTimer(duration) as timer:
        with torch.no_grad():
            log_probs, lengths = model(features_batch)

    print(f"\nInference RTF: {timer.rtf:.3f}")
    print(f"Output shape: {log_probs.shape} (batch, time, vocab)")

    # Greedy decode
    greedy = GreedyDecoder(blank_id=0, idx_to_char=tokenizer.idx_to_char)
    greedy_result = greedy.decode(log_probs)
    greedy_text = tokenizer.decode(greedy_result[0])
    print(f"Greedy decode: '{greedy_text}' ({len(greedy_result[0])} tokens)")

    # Beam search
    beam = BeamSearchDecoder(
        blank_id=0, beam_width=5, idx_to_char=tokenizer.idx_to_char
    )
    beam_result = beam.decode(log_probs.cpu().numpy()[0])
    beam_text = tokenizer.decode(beam_result)
    print(f"Beam search:   '{beam_text}' ({len(beam_result)} tokens)")

    print("\nDemo complete. Model outputs random text (untrained weights).")


def _load_or_create_model(
    model_path: str | None,
    vocab_size: int,
) -> torch.nn.Module:
    """Load a model checkpoint or create a small demo model."""
    from stt.models.ctc import CTCModel

    if model_path and Path(model_path).exists():
        checkpoint = torch.load(model_path, map_location="cpu")
        model = CTCModel(vocab_size=vocab_size)
        model.load_state_dict(checkpoint["model_state_dict"])
        model.eval()
        return model

    # Create a small demo model
    model = CTCModel(
        input_dim=80,
        encoder_dim=64,
        num_heads=4,
        num_layers=2,
        feed_forward_dim=256,
        conv_kernel_size=15,
        vocab_size=vocab_size,
    )
    model.eval()
    return model


def main():
    parser = create_parser()
    args = parser.parse_args()

    if args.command is None:
        parser.print_help()
        sys.exit(1)

    commands = {
        "transcribe": cmd_transcribe,
        "stream": cmd_stream,
        "benchmark": cmd_benchmark,
        "export": cmd_export,
        "serve": cmd_serve,
        "demo": cmd_demo,
    }

    cmd_fn = commands.get(args.command)
    if cmd_fn:
        cmd_fn(args)
    else:
        parser.print_help()


if __name__ == "__main__":
    main()
