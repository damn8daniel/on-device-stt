"""ONNX export for optimized inference with ONNX Runtime.

Exports the CTC model to ONNX format with dynamic axes for variable-length
audio. Includes validation against PyTorch output.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import torch
import torch.nn as nn


def export_to_onnx(
    model: nn.Module,
    output_path: str | Path,
    sample_input: torch.Tensor | None = None,
    input_dim: int = 80,
    opset_version: int = 17,
) -> Path:
    """Export model to ONNX format.

    Args:
        model: PyTorch CTC model
        output_path: path for the .onnx file
        sample_input: example input for tracing (batch, n_mels, n_frames)
        input_dim: mel dim (used if sample_input is None)
        opset_version: ONNX opset version

    Returns:
        Path to the exported ONNX model
    """
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    model.eval()

    if sample_input is None:
        sample_input = torch.randn(1, input_dim, 100)

    # Dynamic axes for variable-length input
    dynamic_axes = {
        "features": {0: "batch", 2: "time"},
        "log_probs": {0: "batch", 1: "time"},
    }

    torch.onnx.export(
        model,
        (sample_input,),
        str(output_path),
        input_names=["features"],
        output_names=["log_probs"],
        dynamic_axes=dynamic_axes,
        opset_version=opset_version,
        do_constant_folding=True,
    )

    return output_path


def validate_onnx(
    model: nn.Module,
    onnx_path: str | Path,
    sample_input: torch.Tensor | None = None,
    input_dim: int = 80,
    atol: float = 1e-4,
) -> dict:
    """Validate ONNX model against PyTorch model output.

    Args:
        model: original PyTorch model
        onnx_path: path to exported ONNX model
        sample_input: test input tensor
        input_dim: mel dim
        atol: absolute tolerance for comparison

    Returns:
        Dict with validation results
    """
    import onnxruntime as ort

    model.eval()

    if sample_input is None:
        sample_input = torch.randn(1, input_dim, 100)

    # PyTorch output
    with torch.no_grad():
        pt_output, _ = model(sample_input)
        pt_output = pt_output.numpy()

    # ONNX Runtime output
    sess = ort.InferenceSession(str(onnx_path))
    ort_output = sess.run(None, {"features": sample_input.numpy()})

    # Compare
    max_diff = np.max(np.abs(pt_output - ort_output[0]))
    mean_diff = np.mean(np.abs(pt_output - ort_output[0]))
    matches = max_diff < atol

    return {
        "valid": matches,
        "max_difference": float(max_diff),
        "mean_difference": float(mean_diff),
        "tolerance": atol,
    }


class ONNXInferenceEngine:
    """ONNX Runtime inference engine for the STT model.

    Provides both batch and streaming inference modes.

    Args:
        model_path: path to ONNX model file
        num_threads: number of inference threads
    """

    def __init__(self, model_path: str | Path, num_threads: int = 4):
        import onnxruntime as ort

        options = ort.SessionOptions()
        options.intra_op_num_threads = num_threads
        options.inter_op_num_threads = num_threads
        options.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL

        self.session = ort.InferenceSession(str(model_path), sess_options=options)
        self.input_name = self.session.get_inputs()[0].name

    def infer(self, features: np.ndarray) -> np.ndarray:
        """Run inference on mel spectrogram features.

        Args:
            features: (batch, n_mels, n_frames) float32 array

        Returns:
            (batch, time, vocab_size) log probabilities
        """
        if features.ndim == 2:
            features = features[np.newaxis, ...]  # add batch dim

        result = self.session.run(None, {self.input_name: features.astype(np.float32)})
        return result[0]

    def infer_streaming(self, chunk: np.ndarray) -> np.ndarray:
        """Run inference on a single streaming chunk.

        Args:
            chunk: (n_mels, n_frames) single chunk

        Returns:
            (time, vocab_size) log probabilities
        """
        result = self.infer(chunk[np.newaxis, ...])
        return result[0]
