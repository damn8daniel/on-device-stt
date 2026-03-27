"""Flask web application for the STT engine.

Simple recording + transcription UI served as a single-page app.
"""

from __future__ import annotations

import io
import tempfile
from pathlib import Path

import numpy as np
import torch
from flask import Flask, request, jsonify, send_from_directory


def create_app(model_path: str | None = None) -> Flask:
    """Create and configure the Flask application.

    Args:
        model_path: optional path to model checkpoint

    Returns:
        Configured Flask app
    """
    app = Flask(__name__, static_folder=None)

    # Web directory for static files
    web_dir = Path(__file__).parent.parent / "web"

    # Lazy-load model on first request
    _state = {"model": None, "tokenizer": None, "extractor": None}

    def _ensure_model():
        if _state["model"] is not None:
            return

        from stt.models.ctc import CTCModel
        from stt.training.tokenizer import CharTokenizer
        from stt.audio.features import MelSpectrogramExtractor

        tokenizer = CharTokenizer(languages=["en", "ru"])
        _state["tokenizer"] = tokenizer
        _state["extractor"] = MelSpectrogramExtractor()

        if model_path and Path(model_path).exists():
            checkpoint = torch.load(model_path, map_location="cpu")
            model = CTCModel(vocab_size=tokenizer.vocab_size)
            model.load_state_dict(checkpoint["model_state_dict"])
        else:
            model = CTCModel(
                input_dim=80, encoder_dim=64, num_heads=4, num_layers=2,
                feed_forward_dim=256, conv_kernel_size=15,
                vocab_size=tokenizer.vocab_size,
            )

        model.eval()
        _state["model"] = model

    @app.route("/")
    def index():
        return send_from_directory(str(web_dir), "index.html")

    @app.route("/api/transcribe", methods=["POST"])
    def transcribe():
        _ensure_model()

        if "audio" not in request.files:
            return jsonify({"error": "No audio file provided"}), 400

        audio_file = request.files["audio"]

        # Save to temp file
        with tempfile.NamedTemporaryFile(suffix=".wav", delete=False) as tmp:
            audio_file.save(tmp.name)
            tmp_path = tmp.name

        try:
            from stt.audio.io import load_audio
            from stt.decoders.greedy import GreedyDecoder
            import time

            waveform, sr = load_audio(tmp_path)
            audio_duration = len(waveform) / sr

            features = _state["extractor"](waveform)
            features_batch = features.unsqueeze(0)

            start = time.perf_counter()
            with torch.no_grad():
                tokens_batch = _state["model"].greedy_decode(features_batch)
            elapsed = time.perf_counter() - start

            text = _state["tokenizer"].decode(tokens_batch[0])
            rtf = elapsed / max(audio_duration, 0.001)

            return jsonify({
                "text": text,
                "duration_s": round(audio_duration, 2),
                "rtf": round(rtf, 4),
                "tokens": len(tokens_batch[0]),
            })

        except Exception as e:
            return jsonify({"error": str(e)}), 500
        finally:
            Path(tmp_path).unlink(missing_ok=True)

    @app.route("/api/info")
    def info():
        _ensure_model()
        model = _state["model"]
        return jsonify({
            "model_parameters": model.num_parameters,
            "vocab_size": _state["tokenizer"].vocab_size,
            "languages": ["en", "ru"],
            "sample_rate": 16000,
        })

    return app
