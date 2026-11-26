"""Blind SNR from the waveform amplitude distribution.

WADA-SNR (Kim & Stern, Interspeech 2008) treats clean-speech amplitudes as
Gamma(shape 0.4) and noise as Gaussian. The statistic
log(E[|z|]) - E[log|z|] is matched to the paper's precomputed integral
table (the Alpha = 0.4 table used by the Ellis MATLAB port and the usual
Python ports) and clipped to that table's range, [-20, 100] dB.

The statistic is scale-invariant. Amplitudes are still peak-normalized,
matching the widely used Python port, so a quiet file and a loud copy
of the same file give the same estimate.
"""

from __future__ import annotations

import numpy as np

# dB grid of the published table, inclusive.
_DB_VALS = np.arange(-20, 101, dtype=np.float64)

# G(SNR) from Chanwoo Kim's Alpha0.4 table. Not strictly increasing at the
# bottom (the -17 dB entry dips); the lookup keeps the original rule of
# taking the rightmost table entry whose G is still below the statistic.
_G_VALS = np.array(
    [
        0.409747739, 0.409869263, 0.409985656, 0.409690892, 0.409861864,
        0.409990055, 0.410271377, 0.410526266, 0.411010238, 0.411432644,
        0.412317178, 0.413372716, 0.415264259, 0.417819198, 0.420772515,
        0.424527992, 0.429188858, 0.435103734, 0.442341951, 0.451614855,
        0.462211529, 0.474916474, 0.488838093, 0.505092356, 0.523537093,
        0.543720882, 0.565324274, 0.588475317, 0.613462118, 0.639544959,
        0.667508177, 0.695837243, 0.724547622, 0.754147993, 0.783231484,
        0.81240985, 0.842197752, 0.871664058, 0.900305039, 0.928804177,
        0.95655449, 0.983534905, 1.010471548, 1.0362095, 1.061364248,
        1.085793118, 1.109481904, 1.132779949, 1.154728256, 1.176273084,
        1.197035028, 1.216716938, 1.235358982, 1.253643127, 1.271038908,
        1.287180295, 1.303028647, 1.318395272, 1.332948173, 1.347009353,
        1.360572696, 1.373455135, 1.385771224, 1.397335037, 1.408563968,
        1.41959619, 1.42983624, 1.439584667, 1.449021764, 1.458048307,
        1.466695685, 1.474869384, 1.48269965, 1.490343394, 1.49748214,
        1.504351061, 1.510764265, 1.516989146, 1.522909703, 1.528578001,
        1.533898351, 1.539121095, 1.543906502, 1.54858517, 1.553107762,
        1.557443906, 1.561649273, 1.565663481, 1.569386712, 1.573077668,
        1.576547638, 1.57980083, 1.583041292, 1.586024961, 1.588806813,
        1.591624771, 1.594196895, 1.596931549, 1.599446005, 1.601850111,
        1.604086681, 1.60627134, 1.608261987, 1.610045475, 1.611924722,
        1.61369656, 1.615340743, 1.616889049, 1.618389159, 1.619853744,
        1.621358779, 1.622681189, 1.623904229, 1.625131432, 1.626324628,
        1.6274027, 1.628427675, 1.629455321, 1.6303307, 1.631280263,
        1.632041021,
    ],
    dtype=np.float64,
)

_EPS = 1e-10


def wada_snr(x: np.ndarray) -> float:
    """Estimated SNR of a waveform in dB, or nan for silence.

    ``x`` is a 1-D waveform (extra axes are flattened). Exact zeros and an
    empty input return nan instead of raising. Any other finite signal is
    peak-normalized and clipped to the table range [-20, 100] dB.
    """
    samples = np.asarray(x, dtype=np.float64).reshape(-1)
    if samples.size == 0 or not np.isfinite(samples).any():
        return float("nan")
    if not np.isfinite(samples).all():
        samples = samples[np.isfinite(samples)]
    peak = float(np.max(np.abs(samples)))
    if peak == 0.0:
        return float("nan")

    samples = samples / peak
    magnitude = np.maximum(np.abs(samples), _EPS)
    # log(E[|z|]) - E[log|z|]. Scale cancels, which is why peak-normalization
    # does not change the estimate.
    moment = float(np.log(magnitude.mean()) - np.log(magnitude).mean())

    below = np.flatnonzero(_G_VALS < moment)
    if below.size == 0:
        estimate = float(_DB_VALS[0])
    elif int(below[-1]) == len(_DB_VALS) - 1:
        estimate = float(_DB_VALS[-1])
    else:
        i = int(below[-1])
        span = float(_G_VALS[i + 1] - _G_VALS[i])
        if span == 0.0:
            estimate = float(_DB_VALS[i])
        else:
            weight = (moment - float(_G_VALS[i])) / span
            estimate = float(_DB_VALS[i]) + weight * float(_DB_VALS[i + 1] - _DB_VALS[i])
    return float(np.clip(estimate, -20.0, 100.0))
