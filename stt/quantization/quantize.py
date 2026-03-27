"""Post-training quantization: dynamic and static INT8 quantization.

Provides utilities to quantize the CTC model for faster on-device inference
with minimal accuracy degradation.
"""

from __future__ import annotations

from pathlib import Path

import torch
import torch.nn as nn
import torch.ao.quantization as quant


def dynamic_quantize(model: nn.Module) -> nn.Module:
    """Apply dynamic quantization (INT8 weights, FP32 activations).

    Dynamic quantization quantizes weights ahead of time and activations
    dynamically at runtime. Best for models dominated by linear layers.

    Args:
        model: PyTorch model (e.g., CTCModel)

    Returns:
        Quantized model
    """
    model.eval()
    quantized = torch.ao.quantization.quantize_dynamic(
        model,
        qconfig_spec={nn.Linear},
        dtype=torch.qint8,
    )
    return quantized


def static_quantize(
    model: nn.Module,
    calibration_fn: callable | None = None,
    calibration_data: list | None = None,
) -> nn.Module:
    """Apply static post-training quantization (INT8 weights + activations).

    Requires calibration data to determine activation ranges.

    Args:
        model: PyTorch model
        calibration_fn: function that runs calibration (model, data) -> None
        calibration_data: list of input tensors for calibration

    Returns:
        Quantized model
    """
    model.eval()
    model.cpu()

    # Set quantization config
    model.qconfig = quant.get_default_qconfig("x86")

    # Fuse common patterns (conv-bn-relu, linear-relu)
    # For Conformer, we fuse what we can
    model_prepared = quant.prepare(model, inplace=False)

    # Run calibration
    if calibration_fn is not None and calibration_data is not None:
        with torch.no_grad():
            calibration_fn(model_prepared, calibration_data)
    elif calibration_data is not None:
        with torch.no_grad():
            for data in calibration_data:
                if isinstance(data, tuple):
                    model_prepared(*data)
                else:
                    model_prepared(data)

    # Convert to quantized model
    quantized = quant.convert(model_prepared, inplace=False)
    return quantized


def get_model_size_mb(model: nn.Module) -> float:
    """Compute the model size in megabytes.

    Args:
        model: PyTorch model

    Returns:
        Size in MB
    """
    import io

    buffer = io.BytesIO()
    torch.save(model.state_dict(), buffer)
    size_bytes = buffer.tell()
    return size_bytes / (1024 * 1024)


def compare_quantization(
    model: nn.Module,
    test_input: torch.Tensor,
    feature_lengths: torch.Tensor | None = None,
) -> dict:
    """Compare original and quantized model sizes and outputs.

    Args:
        model: original PyTorch model
        test_input: sample input tensor (batch, n_mels, n_frames)
        feature_lengths: optional lengths

    Returns:
        Dict with size comparisons
    """
    model.eval()

    # Original model
    orig_size = get_model_size_mb(model)
    with torch.no_grad():
        orig_output, _ = model(test_input, feature_lengths)

    # Dynamic quantization
    dyn_model = dynamic_quantize(model)
    dyn_size = get_model_size_mb(dyn_model)
    with torch.no_grad():
        dyn_output, _ = dyn_model(test_input, feature_lengths)

    # Output difference
    output_diff = torch.abs(orig_output - dyn_output).mean().item()

    return {
        "original_size_mb": round(orig_size, 2),
        "dynamic_quant_size_mb": round(dyn_size, 2),
        "compression_ratio": round(orig_size / max(dyn_size, 0.01), 2),
        "mean_output_difference": round(output_diff, 6),
    }
