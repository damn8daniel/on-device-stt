"""Benchmarking: latency, memory usage, and throughput measurement.

Compare PyTorch FP32, dynamic INT8, and ONNX Runtime inference.
"""

from __future__ import annotations

import time
import tracemalloc
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn


@dataclass
class BenchmarkResult:
    """Results from a single benchmark run."""

    name: str
    avg_latency_ms: float
    std_latency_ms: float
    peak_memory_mb: float
    throughput_rtf: float  # Real-Time Factor (< 1 means faster than real-time)

    def __str__(self) -> str:
        return (
            f"{self.name}:\n"
            f"  Latency: {self.avg_latency_ms:.1f} +/- {self.std_latency_ms:.1f} ms\n"
            f"  Peak memory: {self.peak_memory_mb:.1f} MB\n"
            f"  RTF: {self.throughput_rtf:.3f}"
        )


def benchmark_pytorch(
    model: nn.Module,
    sample_input: torch.Tensor,
    num_runs: int = 50,
    warmup_runs: int = 5,
    audio_duration_s: float = 1.0,
) -> BenchmarkResult:
    """Benchmark PyTorch model inference.

    Args:
        model: PyTorch model
        sample_input: (batch, n_mels, n_frames)
        num_runs: number of timed runs
        warmup_runs: number of warmup runs
        audio_duration_s: duration of the audio in seconds (for RTF)

    Returns:
        BenchmarkResult
    """
    model.eval()

    # Warmup
    with torch.no_grad():
        for _ in range(warmup_runs):
            model(sample_input)

    # Timed runs
    latencies = []
    tracemalloc.start()

    with torch.no_grad():
        for _ in range(num_runs):
            start = time.perf_counter()
            model(sample_input)
            end = time.perf_counter()
            latencies.append((end - start) * 1000)

    _, peak_memory = tracemalloc.get_traced_memory()
    tracemalloc.stop()

    avg_latency = np.mean(latencies)
    std_latency = np.std(latencies)
    rtf = (avg_latency / 1000) / max(audio_duration_s, 0.001)

    return BenchmarkResult(
        name="PyTorch FP32",
        avg_latency_ms=round(avg_latency, 2),
        std_latency_ms=round(std_latency, 2),
        peak_memory_mb=round(peak_memory / (1024 * 1024), 2),
        throughput_rtf=round(rtf, 4),
    )


def benchmark_onnx(
    onnx_path: str | Path,
    sample_input: np.ndarray,
    num_runs: int = 50,
    warmup_runs: int = 5,
    audio_duration_s: float = 1.0,
    num_threads: int = 4,
) -> BenchmarkResult:
    """Benchmark ONNX Runtime inference.

    Args:
        onnx_path: path to ONNX model
        sample_input: (batch, n_mels, n_frames) float32 array
        num_runs: number of timed runs
        warmup_runs: number of warmup runs
        audio_duration_s: audio duration in seconds
        num_threads: ONNX Runtime thread count

    Returns:
        BenchmarkResult
    """
    import onnxruntime as ort

    options = ort.SessionOptions()
    options.intra_op_num_threads = num_threads
    options.inter_op_num_threads = num_threads

    session = ort.InferenceSession(str(onnx_path), sess_options=options)
    input_name = session.get_inputs()[0].name

    feed = {input_name: sample_input.astype(np.float32)}

    # Warmup
    for _ in range(warmup_runs):
        session.run(None, feed)

    # Timed runs
    latencies = []
    tracemalloc.start()

    for _ in range(num_runs):
        start = time.perf_counter()
        session.run(None, feed)
        end = time.perf_counter()
        latencies.append((end - start) * 1000)

    _, peak_memory = tracemalloc.get_traced_memory()
    tracemalloc.stop()

    avg_latency = np.mean(latencies)
    std_latency = np.std(latencies)
    rtf = (avg_latency / 1000) / max(audio_duration_s, 0.001)

    return BenchmarkResult(
        name="ONNX Runtime",
        avg_latency_ms=round(avg_latency, 2),
        std_latency_ms=round(std_latency, 2),
        peak_memory_mb=round(peak_memory / (1024 * 1024), 2),
        throughput_rtf=round(rtf, 4),
    )


def benchmark_model(
    model: nn.Module,
    onnx_path: str | Path | None = None,
    input_dim: int = 80,
    duration_s: float = 5.0,
    sample_rate: int = 16000,
    hop_length: int = 160,
    num_runs: int = 30,
) -> list[BenchmarkResult]:
    """Run comprehensive benchmarks comparing all inference modes.

    Args:
        model: PyTorch CTC model
        onnx_path: optional path to ONNX model
        input_dim: mel dimension
        duration_s: simulated audio duration
        sample_rate: sample rate
        hop_length: hop length
        num_runs: number of benchmark iterations

    Returns:
        List of BenchmarkResult for each mode
    """
    n_frames = int(duration_s * sample_rate / hop_length)
    sample_input_pt = torch.randn(1, input_dim, n_frames)
    sample_input_np = sample_input_pt.numpy()

    results = []

    # PyTorch FP32
    result_fp32 = benchmark_pytorch(
        model, sample_input_pt, num_runs=num_runs, audio_duration_s=duration_s
    )
    results.append(result_fp32)

    # PyTorch Dynamic INT8
    from stt.quantization.quantize import dynamic_quantize

    quant_model = dynamic_quantize(model)
    result_int8 = benchmark_pytorch(
        quant_model, sample_input_pt, num_runs=num_runs, audio_duration_s=duration_s
    )
    result_int8.name = "PyTorch Dynamic INT8"
    results.append(result_int8)

    # ONNX Runtime
    if onnx_path is not None and Path(onnx_path).exists():
        result_onnx = benchmark_onnx(
            onnx_path, sample_input_np, num_runs=num_runs, audio_duration_s=duration_s
        )
        results.append(result_onnx)

    return results
