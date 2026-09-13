#!/usr/bin/env python3
"""Fit the quality-aware score calibration on dev.

    # round 1: overlap only
    python scripts/fit_calibration.py --labels data/dev/labels.jsonl \
        --debug out/dbg_dev_b2_ovl.jsonl --features overlap \
        --base-config config/default.yaml --out config/round1.yaml

    # round 2: add duration
    python scripts/fit_calibration.py --labels data/dev/labels.jsonl \
        --debug out/dbg_dev_r1.jsonl --features overlap log_speech_s \
        --base-config config/round1.yaml --out config/round2.yaml

The baseline maps similarity to a mismatch score with a fixed formula,
`0.5 * (1 - cos)`, which is monotone and parameter-free but treats every turn as
equally trustworthy. It is not: listening to 35 high-scoring same-speaker turns
found 24 dominated by another voice and only one plain model error, so most of
the false-positive budget is spent on turns whose audio does not represent the
labelled speaker.

This fits `P(same speaker | similarity, quality features)` by logistic
regression and reports `1 - P` as the mismatch score. A turn with heavy overlap
needs stronger evidence before it is flagged; a clean one needs less. One
threshold then means different similarity cut-offs in different conditions,
which is the point.

Fitted on dev only and loaded from config at inference. Nothing is fitted at
inference time, and eval is never touched by this script.
"""
from __future__ import annotations

import argparse
import json
import math
from pathlib import Path

import numpy as np

# Names must match the keys the pipeline puts in its `quality` dict.
AVAILABLE = ("overlap", "log_speech_s", "n_chunks", "n_concurrent", "snr_db", "audio_overlap")


def load_jsonl(path: str | Path, key: str = "turn_id") -> dict[str, dict]:
    return {
        json.loads(l)[key]: json.loads(l)
        for l in Path(path).read_text().splitlines() if l.strip()
    }


def build_matrix(labels, dbg, features):
    rows, y, kept = [], [], []
    for tid, d in dbg.items():
        if tid not in labels or "cos_raw" not in d:
            continue
        vals = [d["cos_raw"]]
        ok = True
        for f in features:
            if f == "log_speech_s":
                vals.append(math.log(max(d.get("speech_s", 0.0), 1e-3)))
            elif f in d:
                vals.append(float(d[f]))
            else:
                ok = False
                break
        if not ok:
            continue
        rows.append([1.0, *vals])
        y.append(0.0 if labels[tid]["event_id"] else 1.0)   # 1 = same speaker
        kept.append(tid)
    if not rows:
        raise SystemExit("no usable rows -- does the debug file contain the requested features?")
    return np.array(rows), np.array(y), kept


def fit_logistic(x: np.ndarray, y: np.ndarray, l2: float = 1e-3, iters: int = 60) -> np.ndarray:
    w = np.zeros(x.shape[1])
    w[0] = math.log(max(y.mean(), 1e-6) / max(1 - y.mean(), 1e-6))
    reg = l2 * np.eye(x.shape[1])
    reg[0, 0] = 0.0                      # never penalise the intercept
    for _ in range(iters):
        z = x @ w
        p = 1.0 / (1.0 + np.exp(-np.clip(z, -30, 30)))
        grad = x.T @ (y - p) - reg @ w
        hess = x.T @ (x * (p * (1 - p))[:, None]) + reg + 1e-9 * np.eye(x.shape[1])
        step = np.linalg.solve(hess, grad)
        w = w + step
        if np.abs(step).max() < 1e-9:
            break
    return w


def log_loss(x, y, w) -> float:
    p = 1.0 / (1.0 + np.exp(-np.clip(x @ w, -30, 30)))
    p = np.clip(p, 1e-9, 1 - 1e-9)
    return float(-(y * np.log(p) + (1 - y) * np.log(1 - p)).mean())


def in_sample_operating_point(labels, kept, mismatch, fpr_limit):
    """Rough in-sample check that the fit moves the metric the right way."""
    events: dict[str, list[float]] = {}
    same: list[float] = []
    for tid, m in zip(kept, mismatch, strict=True):
        eid = labels[tid]["event_id"]
        if eid:
            events.setdefault(eid, []).append(m)
        else:
            same.append(m)
    n_events = len({l["event_id"] for l in labels.values() if l["event_id"]})
    best = None
    for thr in np.quantile(same, np.linspace(0.90, 1.0, 400)):
        fp = sum(1 for m in same if m >= thr)
        fpr = fp / len(same)
        if fpr > fpr_limit:
            continue
        caught = sum(1 for ms in events.values() if any(m >= thr for m in ms))
        if best is None or caught > best[1]:
            best = (float(thr), caught, fpr, fp)
    if best is None:
        return None
    thr, caught, fpr, fp = best
    return {"threshold": round(thr, 4), "event_recall": round(caught / n_events, 4),
            "events": f"{caught}/{n_events}", "turn_fpr": round(fpr, 5), "fp_turns": fp}


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--labels", required=True, help="dev labels.jsonl -- never eval")
    p.add_argument("--debug", required=True, help="debug JSONL from run.py on the same split")
    p.add_argument("--features", nargs="+", default=["overlap"], choices=AVAILABLE)
    p.add_argument("--base-config", default="config/default.yaml")
    p.add_argument("--out", required=True, help="config file to write")
    p.add_argument("--l2", type=float, default=1e-3)
    p.add_argument("--fpr-limit", type=float, default=0.01)
    args = p.parse_args()

    if "eval" in str(args.labels) or "test" in str(args.labels):
        raise SystemExit(f"refusing to fit on {args.labels}: calibration is fitted on dev only")

    labels = load_jsonl(args.labels)
    dbg = load_jsonl(args.debug)
    x, y, kept = build_matrix(labels, dbg, args.features)
    w = fit_logistic(x, y, args.l2)

    names = ["bias", "score", *args.features]
    weights = {n: float(round(v, 6)) for n, v in zip(names, w, strict=True)}

    print(f"fitted on {len(kept)} scored turns "
          f"({int(y.sum())} same-speaker, {int((1 - y).sum())} impostor)")
    print(f"features: similarity + {', '.join(args.features)}")
    print(f"log-loss: {log_loss(x, y, w):.4f}  (baseline {log_loss(x, y, np.array([w[0]] + [0.0] * (len(w) - 1))):.4f})\n")
    for n, v in weights.items():
        print(f"  {n:16s} {v:+.4f}")

    if weights["score"] <= 0:
        print("\nWARNING: the similarity weight is not positive, so a higher cosine would "
              "not mean a lower mismatch score. Do not ship this fit.")
    # Sign convention: the model predicts P(same speaker), so a POSITIVE weight on
    # a contamination feature is correct. It says that at equal similarity, a
    # covered turn is still probably the owner -- its low cosine is explained by
    # the crosstalk rather than by a different person -- so that turn needs
    # stronger evidence before it is flagged. A negative weight would mean the
    # opposite and would contradict the listening evidence.
    if "overlap" in args.features and weights["overlap"] < 0:
        print("\nWARNING: the overlap weight is negative, meaning a covered turn is treated "
              "as MORE suspicious at equal similarity. That is the wrong direction given "
              "the case log; check the debug file before shipping.")

    mismatch = 1.0 - 1.0 / (1.0 + np.exp(-np.clip(x @ w, -30, 30)))
    op = in_sample_operating_point(labels, kept, mismatch, args.fpr_limit)
    print("\nin-sample operating point (optimistic: fitted and scored on the same turns)")
    print(f"  {json.dumps(op) if op else 'none within the FPR budget'}")

    out = Path(args.out)
    base_text = Path(args.base_config).read_text()
    try:
        import yaml  # noqa: PLC0415

        cfg = yaml.safe_load(base_text) or {}
        cfg.setdefault("scoring", {})
        cfg["scoring"]["calibration_enabled"] = True
        cfg["scoring"]["calibration_weights"] = weights
        out.write_text(yaml.safe_dump(cfg, sort_keys=False), encoding="utf-8")
    except ImportError:
        out.with_suffix(".weights.json").write_text(json.dumps(weights, indent=2), encoding="utf-8")
        print(f"\nPyYAML missing: wrote weights to {out.with_suffix('.weights.json')}; "
              "paste them into scoring.calibration_weights by hand")
        return 0
    print(f"\nwrote {out}")
    print(f"  python run.py --input data/dev/turns.jsonl --output out/dev_r1.jsonl "
          f"--config {out} --debug-out out/dbg_dev_r1.jsonl")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())