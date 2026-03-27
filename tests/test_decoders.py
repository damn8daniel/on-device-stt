"""Tests for greedy and beam search decoders."""

import numpy as np
import pytest
import torch

from stt.decoders.greedy import GreedyDecoder
from stt.decoders.beam_search import BeamSearchDecoder, _log_add
from stt.decoders.language_model import NgramLanguageModel
from stt.evaluation.metrics import compute_wer, compute_cer, word_error_rate


class TestGreedyDecoder:
    def test_basic_decode(self):
        decoder = GreedyDecoder(blank_id=0)
        # Simulate log probs: (1, 5, 3) — 5 timesteps, 3 vocab
        # Token sequence: blank, 1, 1, 2, blank -> collapse to [1, 2]
        log_probs = np.full((1, 5, 3), -10.0)
        log_probs[0, 0, 0] = -0.1  # blank
        log_probs[0, 1, 1] = -0.1  # token 1
        log_probs[0, 2, 1] = -0.1  # token 1 (repeat, collapsed)
        log_probs[0, 3, 2] = -0.1  # token 2
        log_probs[0, 4, 0] = -0.1  # blank

        result = decoder.decode(log_probs)
        assert result == [[1, 2]]

    def test_all_blanks(self):
        decoder = GreedyDecoder(blank_id=0)
        log_probs = np.full((1, 5, 3), -10.0)
        log_probs[0, :, 0] = -0.1  # all blanks
        result = decoder.decode(log_probs)
        assert result == [[]]

    def test_with_lengths(self):
        decoder = GreedyDecoder(blank_id=0)
        log_probs = np.full((1, 10, 3), -10.0)
        log_probs[0, 0, 1] = -0.1
        log_probs[0, 5, 2] = -0.1  # beyond length, should be ignored
        result = decoder.decode(log_probs, lengths=np.array([3]))
        assert result == [[1]]

    def test_decode_to_string(self):
        idx_to_char = {1: "h", 2: "i"}
        decoder = GreedyDecoder(blank_id=0, idx_to_char=idx_to_char)
        log_probs = np.full((1, 3, 3), -10.0)
        log_probs[0, 0, 1] = -0.1
        log_probs[0, 1, 2] = -0.1
        log_probs[0, 2, 0] = -0.1
        result = decoder.decode_to_string(log_probs)
        assert result == ["hi"]

    def test_streaming_decode(self):
        decoder = GreedyDecoder(blank_id=0)
        chunk1 = np.full((3, 3), -10.0)
        chunk1[0, 1] = -0.1
        chunk1[1, 0] = -0.1
        chunk1[2, 2] = -0.1

        tokens1, state = decoder.decode_streaming(chunk1)
        assert 1 in tokens1 or 2 in tokens1

        chunk2 = np.full((2, 3), -10.0)
        chunk2[0, 2] = -0.1  # same as last
        chunk2[1, 1] = -0.1

        tokens2, state = decoder.decode_streaming(chunk2, state)
        assert isinstance(tokens2, list)


class TestBeamSearchDecoder:
    def test_basic_decode(self):
        decoder = BeamSearchDecoder(blank_id=0, beam_width=3)
        log_probs = np.full((5, 3), -10.0)
        log_probs[0, 1] = -0.1
        log_probs[1, 0] = -0.1
        log_probs[2, 2] = -0.1
        log_probs[3, 0] = -0.1
        log_probs[4, 0] = -0.1

        result = decoder.decode(log_probs)
        assert isinstance(result, list)
        assert 1 in result  # should find token 1

    def test_beam_width_effect(self):
        np.random.seed(42)
        log_probs = np.random.randn(10, 5).astype(np.float32)
        # Log softmax
        log_probs -= np.log(np.exp(log_probs).sum(axis=-1, keepdims=True))

        result_narrow = BeamSearchDecoder(blank_id=0, beam_width=2).decode(log_probs)
        result_wide = BeamSearchDecoder(blank_id=0, beam_width=10).decode(log_probs)
        # Both should produce valid results
        assert isinstance(result_narrow, list)
        assert isinstance(result_wide, list)

    def test_with_lm(self):
        lm = NgramLanguageModel(order=2)
        lm.train(["hello world", "hi there"])

        idx_to_char = {1: "h", 2: "e", 3: "l", 4: "o"}
        decoder = BeamSearchDecoder(
            blank_id=0, beam_width=5, lm=lm, lm_weight=0.1,
            idx_to_char=idx_to_char,
        )
        log_probs = np.random.randn(5, 5).astype(np.float32)
        log_probs -= np.log(np.exp(log_probs).sum(axis=-1, keepdims=True))

        result = decoder.decode(log_probs)
        assert isinstance(result, list)

    def test_batch_decode(self):
        decoder = BeamSearchDecoder(blank_id=0, beam_width=3)
        log_probs = np.random.randn(2, 5, 4).astype(np.float32)
        log_probs -= np.log(np.exp(log_probs).sum(axis=-1, keepdims=True))

        results = decoder.decode_batch(log_probs)
        assert len(results) == 2


class TestLogAdd:
    def test_basic(self):
        assert abs(_log_add(0.0, 0.0) - np.log(2.0)) < 1e-6

    def test_inf(self):
        assert _log_add(float("-inf"), 0.0) == 0.0
        assert _log_add(0.0, float("-inf")) == 0.0


class TestNgramLM:
    def test_train_and_score(self):
        lm = NgramLanguageModel(order=2)
        lm.train(["hello", "help", "world"])
        score = lm.score(list("hel"))
        assert isinstance(score, float)
        assert score < 0  # log prob should be negative

    def test_perplexity(self):
        lm = NgramLanguageModel(order=2)
        lm.train(["abcabc", "abcabc", "abcabc"])
        pp = lm.perplexity(list("abc"))
        assert pp > 0

    def test_score_next(self):
        lm = NgramLanguageModel(order=2)
        lm.train(["hello world"])
        score = lm.score_next(["h"], "e")
        assert isinstance(score, float)

    def test_save_load(self, tmp_path):
        lm = NgramLanguageModel(order=3)
        lm.train(["test data here", "more test data"])

        path = str(tmp_path / "lm.json")
        lm.save(path)
        loaded = NgramLanguageModel.load(path)

        assert loaded.order == 3
        # Scores should match
        tokens = list("test")
        assert abs(lm.score(tokens) - loaded.score(tokens)) < 1e-10


class TestMetrics:
    def test_wer_perfect(self):
        result = word_error_rate("hello world", "hello world")
        assert result["wer"] == 0.0

    def test_wer_all_wrong(self):
        result = word_error_rate("hello world", "foo bar")
        assert result["wer"] == 1.0

    def test_wer_insertion(self):
        result = word_error_rate("hello", "hello world")
        assert result["n_ins"] == 1

    def test_corpus_wer(self):
        refs = ["hello world", "good morning"]
        hyps = ["hello world", "good morning"]
        assert compute_wer(refs, hyps) == 0.0

    def test_corpus_cer(self):
        refs = ["hello"]
        hyps = ["hallo"]
        cer = compute_cer(refs, hyps)
        assert 0 < cer < 1  # one substitution out of 5 chars
