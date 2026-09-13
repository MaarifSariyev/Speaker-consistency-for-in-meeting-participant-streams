"""Audio front-end: load -> mono 16 kHz -> VAD -> chunks.

Two deliberate choices here:

1. `torchaudio.load` is avoided. torchaudio 2.x dropped its own audio backends
   and pyannote.audio 4.x dropped sox/soundfile I/O, so the only portable path
   is soundfile (libsndfile) for reading plus an explicit resampler. WAV-only
   input keeps the dependency surface small; convert MP3 sources once with
   ffmpeg during dataset preparation.
2. Audio access goes through an `AudioProvider` so the pipeline can be tested
   without any audio on disk.
"""
from __future__ import annotations

import wave
from dataclasses import dataclass
from pathlib import Path
from typing import Protocol

import numpy as np

TARGET_SR = 16000


# --------------------------------------------------------------------------- #
# loading
# --------------------------------------------------------------------------- #
def _read_wav_stdlib(path: Path) -> tuple[np.ndarray, int]:
    with wave.open(str(path), "rb") as wf:
        sr = wf.getframerate()
        n_ch = wf.getnchannels()
        width = wf.getsampwidth()
        raw = wf.readframes(wf.getnframes())
    if width == 2:
        x = np.frombuffer(raw, dtype="<i2").astype(np.float32) / 32768.0
    elif width == 4:
        x = np.frombuffer(raw, dtype="<i4").astype(np.float32) / 2147483648.0
    elif width == 1:
        x = (np.frombuffer(raw, dtype=np.uint8).astype(np.float32) - 128.0) / 128.0
    else:
        raise ValueError(f"{path}: unsupported sample width {width}")
    if n_ch > 1:
        x = x.reshape(-1, n_ch).mean(axis=1)
    return x, sr


def load_wav(path: Path) -> tuple[np.ndarray, int]:
    try:
        import soundfile as sf  # noqa: PLC0415
    except ImportError:
        return _read_wav_stdlib(path)
    x, sr = sf.read(str(path), dtype="float32", always_2d=True)
    return x.mean(axis=1), int(sr)


def resample(x: np.ndarray, sr: int, target_sr: int = TARGET_SR) -> np.ndarray:
    if sr == target_sr:
        return x.astype(np.float32, copy=False)
    try:  # best quality, and what we document in the README
        import soxr  # noqa: PLC0415

        return soxr.resample(x, sr, target_sr).astype(np.float32)
    except ImportError:
        pass
    try:
        from math import gcd  # noqa: PLC0415

        from scipy.signal import resample_poly  # noqa: PLC0415

        g = gcd(sr, target_sr)
        return resample_poly(x, target_sr // g, sr // g).astype(np.float32)
    except ImportError:
        n = int(round(len(x) * target_sr / sr))
        idx = np.linspace(0, len(x) - 1, n)
        return np.interp(idx, np.arange(len(x)), x).astype(np.float32)


class AudioProvider(Protocol):
    sample_rate: int

    def load(self, turn) -> np.ndarray:  # noqa: ANN001
        ...


@dataclass
class FileAudioProvider:
    base_dir: Path
    sample_rate: int = TARGET_SR

    def load(self, turn) -> np.ndarray:  # noqa: ANN001
        x, sr = load_wav(turn.resolve_audio(self.base_dir))
        return resample(x, sr, self.sample_rate)


# --------------------------------------------------------------------------- #
# VAD
# --------------------------------------------------------------------------- #
@dataclass
class VadConfig:
    frame_ms: int = 25
    hop_ms: int = 10
    # Threshold is relative to the turn's own loudness: absolute dBFS gates fail
    # badly across the recording-quality range this task specifies.
    rel_db: float = 25.0
    abs_floor_db: float = -55.0
    min_speech_ms: int = 120
    min_gap_ms: int = 120


class EnergyVAD:
    """Baseline VAD: no model download, no extra dependency.

    Round-1 candidate for replacement by silero-vad; keeping the interface
    identical makes that a one-line config change and a fair A/B.
    """

    name = "energy"

    def __init__(self, cfg: VadConfig | None = None, sample_rate: int = TARGET_SR):
        self.cfg = cfg or VadConfig()
        self.sr = sample_rate

    def _frame_db(self, x: np.ndarray) -> tuple[np.ndarray, int, int]:
        cfg = self.cfg
        win = int(self.sr * cfg.frame_ms / 1000)
        hop = int(self.sr * cfg.hop_ms / 1000)
        if len(x) < win:
            return np.empty(0), win, hop
        n_frames = 1 + (len(x) - win) // hop
        frames = np.lib.stride_tricks.as_strided(
            x, shape=(n_frames, win), strides=(x.strides[0] * hop, x.strides[0])
        )
        rms = np.sqrt((frames.astype(np.float64) ** 2).mean(axis=1) + 1e-12)
        return 20 * np.log10(rms + 1e-12), win, hop

    def snr_db(self, x: np.ndarray) -> float:
        """Crude SNR: median level of voiced frames minus median of the rest.

        Far-field audio compresses the whole score range -- reverberation and
        distance pull every cosine down, so the same threshold means something
        different there than on a close-talk channel. The calibration cannot
        account for that without being told, and this is the cheapest way to
        tell it: the VAD already computes the frame energies, so the feature
        costs nothing extra.

        Returned in dB and clamped, since a turn with no detectable silence
        gives an unbounded ratio rather than a useful number.
        """
        db, _, _ = self._frame_db(x)
        if db.size < 4:
            return 0.0
        peak = np.percentile(db, 95)
        thr = max(peak - self.cfg.rel_db, self.cfg.abs_floor_db)
        voiced, quiet = db[db > thr], db[db <= thr]
        if voiced.size == 0 or quiet.size == 0:
            return 40.0
        return float(np.clip(np.median(voiced) - np.median(quiet), 0.0, 60.0))

    def segments(self, x: np.ndarray) -> list[tuple[int, int]]:
        cfg = self.cfg
        db, win, hop = self._frame_db(x)
        if db.size == 0:
            return []
        peak = np.percentile(db, 95)
        thr = max(peak - cfg.rel_db, cfg.abs_floor_db)
        voiced = db > thr

        segs: list[list[int]] = []
        for i, v in enumerate(voiced):
            s, e = i * hop, i * hop + win
            if not v:
                continue
            if segs and s - segs[-1][1] <= int(self.sr * cfg.min_gap_ms / 1000):
                segs[-1][1] = e
            else:
                segs.append([s, e])
        min_len = int(self.sr * cfg.min_speech_ms / 1000)
        return [(s, min(e, len(x))) for s, e in segs if e - s >= min_len]

    def speech_seconds(self, x: np.ndarray) -> float:
        return sum(e - s for s, e in self.segments(x)) / self.sr


# --------------------------------------------------------------------------- #
# chunking
# --------------------------------------------------------------------------- #
@dataclass
class ChunkConfig:
    # ReDimNet is pretrained on 2 s segments and large-margin finetuned on 6 s,
    # so ~3 s windows sit inside the model's comfort zone.
    window_s: float = 3.0
    hop_s: float = 1.5
    min_chunk_s: float = 1.0
    # Concatenating speech regions removes silence but creates artificial joins;
    # exposed as a knob so the tradeoff can be measured, not assumed.
    concat_speech: bool = True


def chunk_turn(
    x: np.ndarray,
    segments: list[tuple[int, int]],
    cfg: ChunkConfig,
    sample_rate: int = TARGET_SR,
) -> list[np.ndarray]:
    if not segments:
        return []
    if cfg.concat_speech:
        speech = np.concatenate([x[s:e] for s, e in segments])
        sources = [speech]
    else:
        sources = [x[s:e] for s, e in segments]

    win = int(cfg.window_s * sample_rate)
    hop = int(cfg.hop_s * sample_rate)
    min_len = int(cfg.min_chunk_s * sample_rate)
    chunks: list[np.ndarray] = []
    for src in sources:
        if len(src) < min_len:
            continue
        if len(src) <= win:
            chunks.append(src)
            continue
        for start in range(0, len(src) - min_len + 1, hop):
            piece = src[start : start + win]
            if len(piece) >= min_len:
                chunks.append(piece)
            if start + win >= len(src):
                break
    return chunks