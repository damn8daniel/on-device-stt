"""ASR evaluation metrics: WER, CER, RTF.

All metrics are implemented from scratch using dynamic programming
(edit distance) without external ASR evaluation libraries.
"""

from __future__ import annotations

import time


def _edit_distance(ref: list, hyp: list) -> tuple[int, int, int, int]:
    """Compute Levenshtein edit distance with operation counts.

    Uses dynamic programming. Returns (distance, substitutions, insertions, deletions).

    Args:
        ref: reference sequence
        hyp: hypothesis sequence

    Returns:
        (distance, n_sub, n_ins, n_del)
    """
    n = len(ref)
    m = len(hyp)

    # DP table: (distance, sub, ins, del)
    dp = [[(0, 0, 0, 0) for _ in range(m + 1)] for _ in range(n + 1)]

    for i in range(n + 1):
        dp[i][0] = (i, 0, 0, i)  # all deletions
    for j in range(m + 1):
        dp[0][j] = (j, 0, j, 0)  # all insertions

    for i in range(1, n + 1):
        for j in range(1, m + 1):
            if ref[i - 1] == hyp[j - 1]:
                dp[i][j] = dp[i - 1][j - 1]
            else:
                sub = dp[i - 1][j - 1]
                ins = dp[i][j - 1]
                dlt = dp[i - 1][j]

                sub_cost = (sub[0] + 1, sub[1] + 1, sub[2], sub[3])
                ins_cost = (ins[0] + 1, ins[1], ins[2] + 1, ins[3])
                del_cost = (dlt[0] + 1, dlt[1], dlt[2], dlt[3] + 1)

                dp[i][j] = min(sub_cost, ins_cost, del_cost, key=lambda x: x[0])

    return dp[n][m]


def word_error_rate(reference: str, hypothesis: str) -> dict:
    """Compute Word Error Rate (WER) for a single pair.

    WER = (S + I + D) / N

    where S = substitutions, I = insertions, D = deletions, N = reference words.

    Args:
        reference: reference transcription
        hypothesis: ASR output

    Returns:
        Dict with wer, n_sub, n_ins, n_del, n_ref
    """
    ref_words = reference.strip().lower().split()
    hyp_words = hypothesis.strip().lower().split()

    if len(ref_words) == 0:
        return {
            "wer": 0.0 if len(hyp_words) == 0 else 1.0,
            "n_sub": 0,
            "n_ins": len(hyp_words),
            "n_del": 0,
            "n_ref": 0,
        }

    dist, n_sub, n_ins, n_del = _edit_distance(ref_words, hyp_words)

    return {
        "wer": dist / len(ref_words),
        "n_sub": n_sub,
        "n_ins": n_ins,
        "n_del": n_del,
        "n_ref": len(ref_words),
    }


def char_error_rate(reference: str, hypothesis: str) -> dict:
    """Compute Character Error Rate (CER) for a single pair.

    CER = (S + I + D) / N   (at the character level)

    Args:
        reference: reference transcription
        hypothesis: ASR output

    Returns:
        Dict with cer, n_sub, n_ins, n_del, n_ref
    """
    ref_chars = list(reference.strip().lower())
    hyp_chars = list(hypothesis.strip().lower())

    if len(ref_chars) == 0:
        return {
            "cer": 0.0 if len(hyp_chars) == 0 else 1.0,
            "n_sub": 0,
            "n_ins": len(hyp_chars),
            "n_del": 0,
            "n_ref": 0,
        }

    dist, n_sub, n_ins, n_del = _edit_distance(ref_chars, hyp_chars)

    return {
        "cer": dist / len(ref_chars),
        "n_sub": n_sub,
        "n_ins": n_ins,
        "n_del": n_del,
        "n_ref": len(ref_chars),
    }


def compute_wer(references: list[str], hypotheses: list[str]) -> float:
    """Compute corpus-level WER across multiple utterances.

    Aggregates errors and reference lengths, then divides.

    Args:
        references: list of reference transcriptions
        hypotheses: list of hypothesis transcriptions

    Returns:
        Corpus WER as a float
    """
    assert len(references) == len(hypotheses), "Mismatched lengths"

    total_errors = 0
    total_ref_words = 0

    for ref, hyp in zip(references, hypotheses):
        result = word_error_rate(ref, hyp)
        total_errors += result["n_sub"] + result["n_ins"] + result["n_del"]
        total_ref_words += result["n_ref"]

    if total_ref_words == 0:
        return 0.0

    return total_errors / total_ref_words


def compute_cer(references: list[str], hypotheses: list[str]) -> float:
    """Compute corpus-level CER across multiple utterances.

    Args:
        references: list of reference transcriptions
        hypotheses: list of hypothesis transcriptions

    Returns:
        Corpus CER as a float
    """
    assert len(references) == len(hypotheses), "Mismatched lengths"

    total_errors = 0
    total_ref_chars = 0

    for ref, hyp in zip(references, hypotheses):
        result = char_error_rate(ref, hyp)
        total_errors += result["n_sub"] + result["n_ins"] + result["n_del"]
        total_ref_chars += result["n_ref"]

    if total_ref_chars == 0:
        return 0.0

    return total_errors / total_ref_chars


def compute_rtf(
    processing_time_s: float,
    audio_duration_s: float,
) -> float:
    """Compute Real-Time Factor.

    RTF = processing_time / audio_duration
    RTF < 1 means faster than real-time.

    Args:
        processing_time_s: time taken to process audio (seconds)
        audio_duration_s: duration of audio (seconds)

    Returns:
        RTF value
    """
    if audio_duration_s <= 0:
        return float("inf")
    return processing_time_s / audio_duration_s


class RTFTimer:
    """Context manager for measuring Real-Time Factor.

    Usage:
        with RTFTimer(audio_duration_s=5.0) as timer:
            # do inference
        print(f"RTF: {timer.rtf:.3f}")
    """

    def __init__(self, audio_duration_s: float):
        self.audio_duration_s = audio_duration_s
        self.start_time = 0.0
        self.elapsed = 0.0
        self.rtf = 0.0

    def __enter__(self):
        self.start_time = time.perf_counter()
        return self

    def __exit__(self, *args):
        self.elapsed = time.perf_counter() - self.start_time
        self.rtf = compute_rtf(self.elapsed, self.audio_duration_s)
