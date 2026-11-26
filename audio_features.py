 
from math import gcd

import numpy as np
import soundfile as sf
from scipy.fft import dct
from scipy.signal import resample_poly

EPS = 1e-10


def load_audio(path, sr=16000):
    """Читає файл, зводить до моно та передискретизує до sr."""
    y, sr_in = sf.read(str(path), dtype="float32", always_2d=True)
    return resample(y.mean(axis=1), sr_in, sr)


def resample(y, sr_in, sr_out):
    if sr_in == sr_out:
        return y.astype(np.float32)
    g = gcd(sr_in, sr_out)
    return resample_poly(y, sr_out // g, sr_in // g).astype(np.float32)


def frames(y, win, hop):
    n = 1 + (len(y) - win) // hop
    return y[np.arange(win)[None, :] + hop * np.arange(n)[:, None]]


def preprocess(y, cfg):
    """Видалення постійної складової, обрізання тиші на краях, нормалізація амплітуди."""
    y = y - y.mean()
    if len(y) >= cfg.win_length:
        energy = 10 * np.log10(np.mean(frames(y, cfg.win_length, cfg.hop_length) ** 2, axis=1) + EPS)
        active = np.where(energy > energy.max() - cfg.trim_db)[0]
        y = y[active[0] * cfg.hop_length: active[-1] * cfg.hop_length + cfg.win_length]
    peak = np.abs(y).max() if y.size else 0.0
    return (0.95 * y / peak if peak > 0 else y).astype(np.float32)


def fix_length(y, n, rng=None):
    """Довжина n відліків: короткий запис повторюється, довгий обрізається (випадково, якщо задано rng)."""
    if len(y) == 0:
        return np.zeros(n, np.float32)
    if len(y) < n:
        return np.tile(y, int(np.ceil(n / len(y))))[:n]
    start = int(rng.integers(0, len(y) - n + 1)) if rng is not None else (len(y) - n) // 2
    return y[start:start + n]


def split_segments(y, n):
    """Фрагменти довжиною n з перекриттям 50 %: (початки у відліках, фрагменти)."""
    if len(y) <= n:
        return [0], [fix_length(y, n)]
    starts = list(range(0, len(y) - n + 1, n // 2))
    if starts[-1] + n < len(y):
        starts.append(len(y) - n)
    return starts, [y[s:s + n] for s in starts]


def power_spectrogram(y, cfg):
    """Енергетичний спектр, форма (n_fft/2 + 1, кадри)."""
    y = np.append(y[0], y[1:] - cfg.pre_emphasis * y[:-1]) if len(y) > 1 else y
    y = np.pad(y, (0, max(0, cfg.win_length - len(y))))
    fr = frames(y, cfg.win_length, cfg.hop_length) * np.hanning(cfg.win_length).astype(np.float32)
    return (np.abs(np.fft.rfft(fr, n=cfg.n_fft, axis=1)) ** 2).T.astype(np.float32)


def linear_filterbank(cfg):
    """Трикутні фільтри, рівномірно розміщені на лінійній шкалі 0 … sr/2."""
    edges = np.linspace(0, cfg.sample_rate / 2, cfg.n_filters + 2)
    bins = np.fft.rfftfreq(cfg.n_fft, 1 / cfg.sample_rate)
    left, center, right = edges[:-2, None], edges[1:-1, None], edges[2:, None]
    return np.maximum(0, np.minimum((bins - left) / (center - left),
                                    (right - bins) / (right - center))).astype(np.float32)


def deltas(f, w=2):
    """Динамічні коефіцієнти (регресія по ±w сусідніх кадрах)."""
    p = np.pad(f, ((0, 0), (w, w)), mode="edge")
    t = f.shape[1]
    return sum(k * (p[:, w + k:w + k + t] - p[:, w - k:w - k + t]) for k in range(1, w + 1)) \
        / (2 * sum(k * k for k in range(1, w + 1)))


def extract_features(y, cfg):
    """Матриця ознак LFCC + Δ + ΔΔ (60 × кадри) з нормалізацією середнього та дисперсії."""
    log_energy = np.log(linear_filterbank(cfg) @ power_spectrogram(y, cfg) + EPS)
    ceps = dct(log_energy, type=2, axis=0, norm="ortho")[:cfg.n_ceps]
    d1 = deltas(ceps)
    f = np.concatenate([ceps, d1, deltas(d1)])
    return ((f - f.mean(axis=1, keepdims=True)) / (f.std(axis=1, keepdims=True) + 1e-5)).astype(np.float32)


def log_spectrogram_db(y, cfg):
    """Спектрограма в дБ для відображення."""
    return 10 * np.log10(power_spectrogram(y, cfg) + EPS)
