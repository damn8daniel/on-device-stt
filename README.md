# On-Device Speech-to-Text Engine

A complete speech-to-text system that runs **entirely on-device** with no external API keys. Supports **English** and **Russian**. Built from the ground up with custom mel spectrogram extraction, Conformer encoder, CTC decoder, and quantization pipeline.

---

## Architecture

```
                        ┌─────────────────────────────────────────────┐
                        │            On-Device STT Pipeline           │
                        └─────────────────────────────────────────────┘

  ┌──────────┐    ┌──────────────┐    ┌─────────────┐    ┌──────────────┐    ┌──────────┐
  │  Audio   │───>│   Feature    │───>│  Conformer  │───>│   Decoder    │───>│   Text   │
  │  Input   │    │  Extraction  │    │   Encoder   │    │  (CTC)       │    │  Output  │
  │ WAV/MP3  │    │  (from       │    │             │    │              │    │          │
  └──────────┘    │   scratch)   │    └─────────────┘    └──────────────┘    └──────────┘
       │          └──────────────┘           │                  │
       │                │                    │                  │
       v                v                    v                  v
  ┌──────────┐    ┌──────────────┐    ┌─────────────┐    ┌──────────────┐
  │ Resample │    │ Mel          │    │ Conv Sub-   │    │ Greedy /     │
  │ to 16kHz │    │ Spectrogram  │    │ sampling    │    │ Beam Search  │
  │          │    │ (custom FFT) │    │ (4x)        │    │ + LM Fusion  │
  └──────────┘    └──────────────┘    └─────────────┘    └──────────────┘
       │                                     │
       v                                     v
  ┌──────────┐                        ┌─────────────┐
  │   VAD    │                        │ 12x Conform-│
  │ (energy  │                        │ er Blocks:  │
  │ + ZCR)   │                        │ FFN + MHSA  │
  └──────────┘                        │ + Conv +FFN │
                                      └─────────────┘
```

### Conformer Block Detail

```
Input
  │
  ├──> + 0.5 * FeedForward(LayerNorm(x))
  │
  ├──> + MultiHeadSelfAttention(LayerNorm(x))   ← global context
  │
  ├──> + ConvolutionModule(LayerNorm(x))          ← local context
  │         │
  │         ├── Pointwise Conv → GLU
  │         ├── Depthwise Conv (kernel=31)
  │         ├── BatchNorm → Swish
  │         └── Pointwise Conv
  │
  ├──> + 0.5 * FeedForward(LayerNorm(x))
  │
  └──> LayerNorm
         │
       Output
```

### Quantization & Deployment

```
  PyTorch Model (FP32)
        │
        ├──> Dynamic Quantization (INT8 weights)
        │         └── ~2-4x smaller, minimal accuracy loss
        │
        ├──> Static Quantization (INT8 weights + activations)
        │         └── Requires calibration data
        │
        └──> ONNX Export
                  └── ONNX Runtime inference
                        └── Optimized for CPU, ~1.5-3x speedup
```

---

## Features

- **Audio processing from scratch**: mel spectrogram via custom FFT/windowing/filterbank (not a torchaudio wrapper)
- **Voice Activity Detection**: energy + zero-crossing rate based
- **Conformer encoder**: convolution-augmented transformer (self-attention + depthwise conv)
- **CTC decoding**: greedy decoder for real-time, beam search with n-gram LM fusion
- **Quantization**: dynamic INT8, static INT8, ONNX export with benchmarking
- **Streaming**: chunk-by-chunk processing for real-time transcription
- **Multilingual**: English + Russian character tokenizer
- **Evaluation**: WER, CER, RTF metrics implemented from scratch
- **Web UI**: browser-based recording + transcription interface
- **Zero external APIs**: everything runs locally, offline

---

## Quick Start

```bash
# Install
pip install -e .

# Run demo (no training / data needed)
python -m stt demo

# Transcribe a file
stt transcribe audio.wav
stt transcribe audio.wav --beam --beam-width 10

# Streaming demo
python examples/streaming_demo.py

# Run benchmarks
stt benchmark --duration 5 --runs 30

# Start web UI
stt serve --port 5000

# Export to ONNX
stt export --model checkpoint.pt --output model.onnx
```

---

## Project Structure

```
on-device-stt/
├── stt/
│   ├── audio/
│   │   ├── features.py         # Mel spectrogram from scratch (FFT, filterbank)
│   │   ├── vad.py              # Voice Activity Detection (energy + ZCR)
│   │   ├── augmentation.py     # SpecAugment, speed perturbation, noise mixing
│   │   └── io.py               # Audio loading (WAV/MP3/FLAC) and resampling
│   ├── models/
│   │   ├── conformer.py        # Conformer encoder (FFN + MHSA + Conv blocks)
│   │   ├── ctc.py              # CTC model (encoder + linear head + loss)
│   │   ├── attention.py        # Multi-head self-attention + positional encoding
│   │   └── subsampling.py      # Conv2d subsampling (4x temporal reduction)
│   ├── decoders/
│   │   ├── greedy.py           # Greedy CTC decoder (argmax + collapse)
│   │   ├── beam_search.py      # Pure Python CTC prefix beam search + LM
│   │   └── language_model.py   # N-gram LM with backoff smoothing
│   ├── quantization/
│   │   ├── quantize.py         # Dynamic + static INT8 quantization
│   │   ├── export_onnx.py      # ONNX export + validation + inference engine
│   │   └── benchmark.py        # Latency, memory, RTF benchmarking
│   ├── training/
│   │   ├── trainer.py          # Training loop (warmup + cosine LR, grad clip)
│   │   ├── dataset.py          # Audio dataset with augmentation
│   │   └── tokenizer.py        # Character tokenizer (EN + RU)
│   ├── evaluation/
│   │   └── metrics.py          # WER, CER, RTF (edit distance from scratch)
│   ├── config.py               # Dataclass-based configuration
│   └── cli.py                  # CLI: transcribe, stream, benchmark, serve, demo
├── web/
│   └── index.html              # Recording + transcription web UI
├── tests/
│   ├── test_features.py        # Mel spectrogram tests
│   ├── test_conformer.py       # Model architecture tests
│   └── test_decoders.py        # Decoder + metrics tests
├── examples/
│   ├── transcribe_file.py      # File transcription example
│   └── streaming_demo.py       # Streaming transcription example
├── config.yaml                 # Default configuration
├── pyproject.toml              # Package metadata + dependencies
└── requirements.txt            # Pip requirements
```

---

## Technical Details

### Mel Spectrogram (from scratch)

The feature extraction pipeline in `stt/audio/features.py` is implemented entirely from NumPy/SciPy primitives:

1. **Framing**: split signal into overlapping frames (25ms window, 10ms hop)
2. **Windowing**: apply Hann window (implemented manually)
3. **FFT**: `np.fft.rfft` on each frame
4. **Power spectrum**: `|FFT|^2`
5. **Mel filterbank**: triangular filters on mel scale (HTK formula)
6. **Log compression**: `log(mel_spec + epsilon)`

### Beam Search Decoder (pure Python)

CTC prefix beam search in `stt/decoders/beam_search.py`:

- Maintains beam of hypotheses with separate blank/non-blank probabilities
- Handles CTC repeat tokens correctly (blank-separated repeats)
- Optional n-gram LM shallow fusion for improved accuracy
- Length normalisation to avoid short-hypothesis bias

### Quantization Pipeline

Three inference modes compared in `stt/quantization/benchmark.py`:

| Mode | Weights | Activations | Typical Speedup |
|------|---------|-------------|-----------------|
| FP32 | float32 | float32 | 1x (baseline) |
| Dynamic INT8 | int8 | float32 | 1.5-2x |
| ONNX Runtime | optimized | optimized | 2-3x |

---

## Stack

| Component | Technology |
|-----------|-----------|
| Deep learning | PyTorch 2.1+ |
| Audio I/O | soundfile, librosa |
| Feature extraction | NumPy, SciPy (from scratch) |
| Optimized inference | ONNX Runtime |
| Web UI | Flask + vanilla JS |
| Configuration | PyYAML + dataclasses |

---

## License

MIT
