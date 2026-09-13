"""Speaker embedding backends.

Every backend returns L2-normalised float32 embeddings of shape (n, dim), so the
rest of the pipeline is model-agnostic and swapping models is a config change.
Heavy imports are lazy: `run.py --embedder dummy` must work with numpy alone.
"""
from __future__ import annotations

from typing import Protocol

import numpy as np

TARGET_SR = 16000


def l2_normalise(v: np.ndarray) -> np.ndarray:
    v = np.atleast_2d(np.asarray(v, dtype=np.float32))
    return v / (np.linalg.norm(v, axis=1, keepdims=True) + 1e-9)


class Embedder(Protocol):
    name: str
    dim: int

    def embed(self, chunks: list[np.ndarray], sample_rate: int = TARGET_SR) -> np.ndarray:
        ...


class DummyEmbedder:
    """Deterministic, dependency-free stand-in.

    Projects a 24-band mean log-magnitude spectrum through a fixed random
    matrix. It carries no real speaker discrimination, but it is stable and
    order-independent, which is exactly what the causality test needs.
    """

    name = "dummy"

    def __init__(self, dim: int = 64, n_bands: int = 24, seed: int = 0):
        self.dim = dim
        self.n_bands = n_bands
        self._w = np.random.default_rng(seed).normal(size=(dim, n_bands)).astype(np.float32)

    def _features(self, x: np.ndarray, sample_rate: int) -> np.ndarray:
        n_fft = 512
        hop = 160
        if len(x) < n_fft:
            x = np.pad(x, (0, n_fft - len(x)))
        n_frames = 1 + (len(x) - n_fft) // hop
        frames = np.lib.stride_tricks.as_strided(
            x, shape=(n_frames, n_fft), strides=(x.strides[0] * hop, x.strides[0])
        )
        spec = np.abs(np.fft.rfft(frames * np.hanning(n_fft), axis=1))
        edges = np.linspace(0, spec.shape[1], self.n_bands + 1).astype(int)
        bands = np.stack(
            [spec[:, edges[i] : max(edges[i] + 1, edges[i + 1])].mean(axis=1) for i in range(self.n_bands)],
            axis=1,
        )
        return np.log(bands.mean(axis=0) + 1e-8).astype(np.float32)

    def embed(self, chunks: list[np.ndarray], sample_rate: int = TARGET_SR) -> np.ndarray:
        if not chunks:
            return np.zeros((0, self.dim), dtype=np.float32)
        feats = np.stack([self._features(c, sample_rate) for c in chunks])
        return l2_normalise(feats @ self._w.T)


class ReDimNetEmbedder:
    """ReDimNet via torch.hub (Yakovlev et al., Interspeech 2024).

    Input must be 1-channel 16 kHz. Weights are cached under TORCH_HOME; see
    scripts/download_models.py for the offline-friendly path.
    """

    name = "redimnet"

    def __init__(
        self,
        model_name: str = "b2",
        train_type: str = "ft_lm",
        dataset: str = "vox2",
        device: str = "cpu",
        num_threads: int | None = None,
    ):
        import torch  # noqa: PLC0415

        if num_threads:
            torch.set_num_threads(num_threads)
        self._torch = torch
        self.device = device
        self.model = torch.hub.load(
            "IDRnD/ReDimNet",
            "ReDimNet",
            model_name=model_name,
            train_type=train_type,
            dataset=dataset,
            verbose=False,
        )
        self.model.eval().to(device)
        with torch.inference_mode():
            probe = self.model(torch.zeros(1, TARGET_SR, device=device))
        self.dim = int(probe.shape[-1])
        self.name = f"redimnet-{model_name}-{train_type}-{dataset}"

    def embed(self, chunks: list[np.ndarray], sample_rate: int = TARGET_SR) -> np.ndarray:
        if not chunks:
            return np.zeros((0, self.dim), dtype=np.float32)
        if sample_rate != TARGET_SR:
            raise ValueError(f"{self.name} expects {TARGET_SR} Hz, got {sample_rate}")
        torch = self._torch
        width = max(len(c) for c in chunks)
        batch = np.zeros((len(chunks), width), dtype=np.float32)
        for i, c in enumerate(chunks):
            batch[i, : len(c)] = c
        with torch.inference_mode():
            out = self.model(torch.from_numpy(batch).to(self.device))
        return l2_normalise(out.cpu().numpy())


class SpeechBrainEmbedder:
    """ECAPA-TDNN baseline (speechbrain/spkrec-ecapa-voxceleb)."""

    name = "ecapa"

    def __init__(self, source: str = "speechbrain/spkrec-ecapa-voxceleb", device: str = "cpu"):
        import torch  # noqa: PLC0415
        from speechbrain.inference.speaker import EncoderClassifier  # noqa: PLC0415

        self._torch = torch
        self.device = device
        self.model = EncoderClassifier.from_hparams(source=source, run_opts={"device": device})
        self.dim = 192

    def embed(self, chunks: list[np.ndarray], sample_rate: int = TARGET_SR) -> np.ndarray:
        if not chunks:
            return np.zeros((0, self.dim), dtype=np.float32)
        torch = self._torch
        width = max(len(c) for c in chunks)
        batch = np.zeros((len(chunks), width), dtype=np.float32)
        lens = np.zeros(len(chunks), dtype=np.float32)
        for i, c in enumerate(chunks):
            batch[i, : len(c)] = c
            lens[i] = len(c) / width
        with torch.inference_mode():
            out = self.model.encode_batch(
                torch.from_numpy(batch).to(self.device),
                torch.from_numpy(lens).to(self.device),
            )
        return l2_normalise(out.squeeze(1).cpu().numpy())


_REGISTRY = {
    "dummy": DummyEmbedder,
    "redimnet": ReDimNetEmbedder,
    "ecapa": SpeechBrainEmbedder,
}


def build_embedder(name: str, **kwargs) -> Embedder:
    if name not in _REGISTRY:
        raise ValueError(f"unknown embedder '{name}'; available: {sorted(_REGISTRY)}")
    return _REGISTRY[name](**kwargs)
