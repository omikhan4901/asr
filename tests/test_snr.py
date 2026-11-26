"""WADA-SNR: monotonic on noise added to clean speech-like audio, safe on silence."""

from __future__ import annotations

import math

import numpy as np

from bangla_asr.common.snr import _DB_VALS, _G_VALS, wada_snr


def _speech_like(n: int, rng: np.random.Generator) -> np.ndarray:
    """Random-sign Gamma(0.4) amplitudes: the clean-speech model in Kim & Stern."""
    amplitude = rng.gamma(0.4, 1.0, size=n)
    sign = rng.choice(np.array([-1.0, 1.0]), size=n)
    return amplitude * sign


def _add_white_noise(clean: np.ndarray, snr_db: float, rng: np.random.Generator) -> np.ndarray:
    power = float(np.mean(clean ** 2))
    sigma = math.sqrt(power / (10.0 ** (snr_db / 10.0)))
    return clean + rng.normal(0.0, sigma, size=clean.shape)


def test_table_covers_published_range() -> None:
    assert len(_DB_VALS) == 121 and len(_G_VALS) == 121
    assert float(_DB_VALS[0]) == -20.0 and float(_DB_VALS[-1]) == 100.0
    # Anchors from the Alpha = 0.4 table (0 dB and 100 dB).
    assert _G_VALS[20] == np.float64("0.462211529")
    assert _G_VALS[-1] == np.float64("1.632041021")


def test_noise_on_speech_like_is_monotonic() -> None:
    rng = np.random.default_rng(0)
    clean = _speech_like(16000 * 5, rng)
    estimates = [wada_snr(_add_white_noise(clean, snr_db, rng)) for snr_db in (0, 10, 20)]
    assert estimates[0] < estimates[1] < estimates[2], estimates
    for estimate in estimates:
        assert type(estimate) is float
        assert -20.0 <= estimate <= 100.0


def test_silence_returns_nan() -> None:
    for samples in (np.zeros(16000), np.zeros(1), np.array([0.0, 0.0, 0.0]), np.array([])):
        estimate = wada_snr(samples)
        assert type(estimate) is float
        assert math.isnan(estimate)


if __name__ == "__main__":
    test_table_covers_published_range()
    test_noise_on_speech_like_is_monotonic()
    test_silence_returns_nan()
    print("[PASS] SNR tests")
