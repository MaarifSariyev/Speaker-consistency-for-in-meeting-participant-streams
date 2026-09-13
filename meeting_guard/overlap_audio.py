"""Overlapped speech measured from the turn's own audio.

`overlap.py` estimates contamination from the timestamps of turns that started
earlier. That catches a talker who was already going, which is the common case,
but it is blind to one who starts mid-turn — and the case log says that blind
spot is expensive. Five of the six false positives that survived rounds 1 and 2
have a causal overlap of exactly 0.00 while listening finds a dominant foreign
voice in each, and the annotated overlap for those turns is 1.00.

Worse, the blind spot does not merely fail to help. A calibration that trusts
the overlap feature reads 0.00 as "clean audio", concludes that a low similarity
must mean a different person, and becomes *more* confident. Those six turns moved
from the 99.3rd to the 99.8th percentile of same-speaker scores between the
baseline and round 2.

This detector looks only at the current turn's waveform, so there is no
causality question at all: nothing about earlier or later turns enters it.

Requires pyannote.audio and a segmentation model. The model is gated on the Hub;
accept its terms once, then either log in with `huggingface-cli login` or point
`model` at a local checkpoint so runs work offline.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np


@dataclass
class OverlapAudioConfig:
    enabled: bool = False
    model: str = "pyannote/segmentation-3.0"
    device: str = "cpu"
    # A frame counts as overlapped when two or more speakers are active in it.
    min_speakers: int = 2
    # Activation threshold applied to per-speaker probabilities.
    activation: float = 0.5
    # Turns shorter than this are reported as 0.0 rather than run through the
    # model: the segmentation receptive field needs some context to be useful.
    min_duration_s: float = 0.5


class AudioOverlapDetector:
    """Fraction of a turn in which two or more speakers are simultaneously active."""

    name = "pyannote-segmentation"

    def __init__(self, cfg: OverlapAudioConfig):
        self.cfg = cfg
        self._model = None
        self._inference = None
        self._powerset = None
        self._torch = None

    # ------------------------------------------------------------------ #
    def _lazy_init(self) -> None:
        if self._inference is not None:
            return
        import torch  # noqa: PLC0415
        from pyannote.audio import Inference, Model  # noqa: PLC0415

        self._torch = torch
        self._model = Model.from_pretrained(self.cfg.model)
        self._model.eval().to(self.cfg.device)
        self._inference = Inference(
            self._model, step=2.5, batch_size=1, device=torch.device(self.cfg.device)
        )

        # segmentation-3.0 predicts a powerset over speaker combinations rather
        # than one probability per speaker; it has to be expanded before the
        # number of concurrent speakers can be counted.
        spec = self._model.specifications
        if getattr(spec, "powerset", False):
            from pyannote.audio.utils.powerset import Powerset  # noqa: PLC0415

            self._powerset = Powerset(
                len(spec.classes), spec.powerset_max_classes
            )

    # ------------------------------------------------------------------ #
    def ratio(self, waveform: np.ndarray, sample_rate: int) -> float:
        cfg = self.cfg
        dur = len(waveform) / sample_rate
        if dur < cfg.min_duration_s or waveform.size == 0:
            return 0.0
        self._lazy_init()
        torch = self._torch

        wav = torch.from_numpy(np.ascontiguousarray(waveform, dtype=np.float32))[None, :]
        with torch.inference_mode():
            out = self._inference({"waveform": wav, "sample_rate": sample_rate})

        # Inference returns either a SlidingWindowFeature or a plain array
        scores = np.asarray(out.data if hasattr(out, "data") else out)
        if scores.ndim == 1:
            scores = scores[:, None]

        if self._powerset is not None:
            logits = torch.from_numpy(scores.astype(np.float32))[None, ...]
            with torch.inference_mode():
                multilabel = self._powerset.to_multilabel(logits)
            active = multilabel[0].cpu().numpy() > 0.5
        else:
            active = scores > cfg.activation

        if active.size == 0:
            return 0.0
        n_active = active.sum(axis=-1)
        return float((n_active >= cfg.min_speakers).mean())