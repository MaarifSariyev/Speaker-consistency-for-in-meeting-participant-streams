"""Turn -> mismatch_score.

Baseline is intentionally plain: cosine against the centroid, mean over chunks,
and a fixed monotone map into [0, 1]. Score normalisation and quality-aware
calibration are wired in but disabled by default, so each one can be turned on
as a measured revision rather than shipped as an unexamined default.
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np


@dataclass
class ScoringConfig:
    # How chunk-level similarities collapse into one turn score.
    #   mean -> robust, but a mid-turn speaker change gets averaged away
    #   min  -> sensitive to a change inside the turn, but fires on crosstalk
    #   p10  -> compromise; round-2 experiment
    aggregate: str = "mean"
    # --- AS-Norm (Yin et al. 2008), off by default ---
    asnorm_enabled: bool = False
    asnorm_top_k: int = 300
    cohort_path: str | None = None
    # --- quality-aware calibration (QMF, Thienpondt et al. 2020), off by default ---
    calibration_enabled: bool = False
    calibration_weights: dict[str, float] = field(default_factory=dict)


def aggregate(sims: np.ndarray, mode: str) -> float:
    if not len(sims):
        raise ValueError("no chunk similarities to aggregate")
    if mode == "mean":
        return float(sims.mean())
    if mode == "min":
        return float(sims.min())
    if mode == "max":
        return float(sims.max())
    if mode.startswith("p"):
        return float(np.percentile(sims, float(mode[1:])))
    raise ValueError(f"unknown aggregate mode '{mode}'")


class Scorer:
    def __init__(self, cfg: ScoringConfig):
        self.cfg = cfg
        self._cohort: np.ndarray | None = None
        if cfg.asnorm_enabled:
            if not cfg.cohort_path:
                raise ValueError("asnorm_enabled requires cohort_path")
            self._cohort = np.load(cfg.cohort_path).astype(np.float32)

    def _asnorm(self, raw: float, emb: np.ndarray, fingerprint: np.ndarray) -> float:
        """Symmetric adaptive s-norm against a fixed impostor cohort."""
        assert self._cohort is not None
        k = self.cfg.asnorm_top_k
        out = []
        for vec in (emb, fingerprint):
            s = np.sort(self._cohort @ vec)[::-1][:k]
            out.append((float(s.mean()), float(s.std() + 1e-6)))
        (mu_e, sd_e), (mu_f, sd_f) = out
        return 0.5 * ((raw - mu_e) / sd_e + (raw - mu_f) / sd_f)

    def _calibrate(self, score: float, quality: dict[str, float]) -> float:
        """Logistic mapping with quality measure functions.

        Weights are fitted offline on the dev split only (scripts/fit_calibration.py)
        and loaded from config -- never fitted at inference time.
        """
        w = self.cfg.calibration_weights
        z = w.get("bias", 0.0) + w.get("score", 1.0) * score
        for key, value in quality.items():
            z += w.get(key, 0.0) * value
        return float(1.0 / (1.0 + np.exp(-z)))

    def score_turn(
        self,
        chunk_embs: np.ndarray,
        fingerprint: np.ndarray,
        quality: dict[str, float] | None = None,
    ) -> tuple[float, dict[str, float]]:
        """Return (mismatch_score in [0, 1], diagnostics)."""
        sims = chunk_embs @ fingerprint
        raw = aggregate(sims, self.cfg.aggregate)
        diag = {
            "cos_raw": raw,
            "cos_mean": float(sims.mean()),
            "cos_min": float(sims.min()),
            "cos_max": float(sims.max()),
            "n_chunks": float(len(sims)),
        }

        score = raw
        if self._cohort is not None:
            mean_emb = chunk_embs.mean(axis=0)
            mean_emb = mean_emb / (np.linalg.norm(mean_emb) + 1e-9)
            score = self._asnorm(raw, mean_emb.astype(np.float32), fingerprint)
            diag["asnorm"] = score

        if self.cfg.calibration_enabled:
            p_same = self._calibrate(score, quality or {})
            mismatch = 1.0 - p_same
        else:
            # Monotone, parameter-free, and bounded: cosine in [-1, 1] -> [0, 1].
            mismatch = 0.5 * (1.0 - float(np.clip(score, -1.0, 1.0)))
        diag["mismatch"] = float(mismatch)
        return float(np.clip(mismatch, 0.0, 1.0)), diag
