from __future__ import annotations

from pathlib import Path

import librosa
import numpy as np
import soundfile as sf


def load_mono(path: str | Path, sr: int) -> np.ndarray:
    y, _ = librosa.load(str(path), sr=sr, mono=True)
    return y.astype(np.float32)


def write_wav(path: str | Path, y: np.ndarray, sr: int) -> None:
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    sf.write(str(path), y, sr, subtype="PCM_16")


def voiced_audio(y: np.ndarray, top_db: int = 35) -> np.ndarray:
    intervals = librosa.effects.split(y, top_db=top_db)
    if len(intervals) == 0:
        return y
    parts = [y[s:e] for s, e in intervals if e > s]
    if not parts:
        return y
    return np.concatenate(parts).astype(np.float32)


def compute_ltas_db(
    y: np.ndarray,
    sr: int,
    n_fft: int = 1024,
    hop_length: int = 256,
    vad_top_db: int = 35,
) -> tuple[np.ndarray, np.ndarray]:
    yv = voiced_audio(y, top_db=vad_top_db)
    if len(yv) < n_fft:
        pad = n_fft - len(yv)
        yv = np.pad(yv, (0, pad))
    spec = np.abs(librosa.stft(yv, n_fft=n_fft, hop_length=hop_length, window="hann")) + 1e-8
    ltas = np.mean(spec, axis=1)
    ltas_db = 20.0 * np.log10(ltas + 1e-8)
    freqs = librosa.fft_frequencies(sr=sr, n_fft=n_fft)
    return freqs.astype(np.float32), ltas_db.astype(np.float32)


def smooth_one_third_octave(spec_db: np.ndarray, freqs_hz: np.ndarray) -> np.ndarray:
    out = np.zeros_like(spec_db)
    for i, f in enumerate(freqs_hz):
        if f <= 0.0:
            out[i] = spec_db[i]
            continue
        low = f * np.power(2.0, -1.0 / 6.0)
        high = f * np.power(2.0, 1.0 / 6.0)
        mask = (freqs_hz >= low) & (freqs_hz <= high)
        if np.any(mask):
            out[i] = np.mean(spec_db[mask])
        else:
            out[i] = spec_db[i]
    return out.astype(np.float32)


def interp_log_freq(
    curve_db: np.ndarray,
    freqs_hz: np.ndarray,
    out_bins: int,
    f_min: float,
    f_max: float,
) -> tuple[np.ndarray, np.ndarray]:
    mask = (freqs_hz >= max(1.0, f_min)) & (freqs_hz <= f_max)
    x = np.log(freqs_hz[mask] + 1e-8)
    y = curve_db[mask]
    out_freq = np.geomspace(max(1.0, f_min), f_max, out_bins).astype(np.float32)
    out_curve = np.interp(np.log(out_freq), x, y).astype(np.float32)
    return out_freq, out_curve


def gaussian_band_basis(
    freq_grid_hz: np.ndarray,
    band_centers_hz: np.ndarray,
    sigma_oct: float = 1.0 / 6.0,
) -> np.ndarray:
    f = np.maximum(freq_grid_hz[:, None], 1.0)
    c = np.maximum(band_centers_hz[None, :], 1.0)
    d_oct = np.log2(f / c)
    basis = np.exp(-0.5 * np.square(d_oct / sigma_oct))
    basis /= np.maximum(np.sum(basis, axis=1, keepdims=True), 1e-8)
    return basis.astype(np.float32)


def fit_band_gains_from_curve(
    diff_curve_db: np.ndarray,
    freq_grid_hz: np.ndarray,
    band_centers_hz: np.ndarray,
    sigma_oct: float = 1.0 / 6.0,
    gain_min_db: float = -6.0,
    gain_max_db: float = 6.0,
) -> np.ndarray:
    basis = gaussian_band_basis(freq_grid_hz, band_centers_hz, sigma_oct=sigma_oct)
    # Least squares on a smooth basis; tiny and stable for PoC.
    bt = basis.T
    lhs = bt @ basis + np.eye(bt.shape[0], dtype=np.float32) * 1e-4
    rhs = bt @ diff_curve_db.astype(np.float32)
    gains = np.linalg.solve(lhs, rhs)
    gains = np.clip(gains, gain_min_db, gain_max_db)
    return gains.astype(np.float32)


def curve_from_band_gains(
    gains_db: np.ndarray,
    freq_grid_hz: np.ndarray,
    band_centers_hz: np.ndarray,
    sigma_oct: float = 1.0 / 6.0,
) -> np.ndarray:
    basis = gaussian_band_basis(freq_grid_hz, band_centers_hz, sigma_oct=sigma_oct)
    return (basis @ gains_db.astype(np.float32)).astype(np.float32)


def apply_curve_eq_stft(y: np.ndarray, sr: int, curve_db: np.ndarray, curve_freq_hz: np.ndarray) -> np.ndarray:
    n_fft = 1024
    hop = 256
    stft = librosa.stft(y, n_fft=n_fft, hop_length=hop, window="hann")
    freqs = librosa.fft_frequencies(sr=sr, n_fft=n_fft)
    interp_curve = np.interp(freqs, curve_freq_hz, curve_db, left=curve_db[0], right=curve_db[-1]).astype(np.float32)
    gain = np.power(10.0, interp_curve / 20.0).astype(np.float32)
    stft_eq = stft * gain[:, None]
    y_out = librosa.istft(stft_eq, hop_length=hop, window="hann", length=len(y))
    max_abs = float(np.max(np.abs(y_out))) + 1e-8
    if max_abs > 0.99:
        y_out = y_out * (0.99 / max_abs)
    return y_out.astype(np.float32)
