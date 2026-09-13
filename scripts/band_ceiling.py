#!/usr/bin/env python3
"""How much recall is available from duration-conditioned thresholds alone?

    python scripts/band_ceiling.py --results out/dev_b2.jsonl --debug out/dbg_dev_b2.jsonl

Compares two decision rules at the SAME false-positive budget:

  flat    one threshold for every turn (what the baseline does)
  banded  one threshold per speech-duration band

Both are calibrated the same way: sweep the operating quantile until the
measured turn-level FPR is at or below the limit, then read off event recall.
Equal FPR is the whole point -- a banded rule tuned at a looser budget would
look better for free.

This is an upper bound on what a duration-aware calibration can buy, measured
on dev only. It is diagnostic, not a system change: the bands are fitted on the
same data they are scored on, so the real gain will be lower.
"""
from __future__ import annotations

import argparse
import collections
import json
from pathlib import Path


def load(path: str) -> dict[str, dict]:
    return {
        json.loads(l)["turn_id"]: json.loads(l)
        for l in Path(path).read_text().splitlines()
        if l.strip()
    }


def thr_for(xs: list[float], alpha: float) -> float:
    """Smallest threshold whose same-speaker flag rate is at most alpha.

    Indexing a quantile directly breaks when scores are heavily tied: the
    threshold lands on a value shared by many turns and `>=` flags all of them
    at once. Stepping just above the k-th largest score excludes ties instead,
    which errs toward fewer false positives.
    """
    if not xs:
        return float("inf")
    desc = sorted(xs, reverse=True)
    k = int(alpha * len(desc))
    return (desc[0] if k == 0 else desc[k - 1]) + 1e-9


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--labels", default="data/dev/labels.jsonl")
    p.add_argument("--results", required=True)
    p.add_argument("--debug", required=True)
    p.add_argument("--fpr-limit", type=float, default=0.01)
    p.add_argument("--n-bands", type=int, default=6)
    args = p.parse_args()

    labels, res, dbg = load(args.labels), load(args.results), load(args.debug)

    scored = [
        (dbg[t].get("speech_s", 0.0), r["mismatch_score"], bool(labels[t]["event_id"]), t)
        for t, r in res.items()
        if r["status"] == "scored" and t in dbg and t in labels
    ]
    scored.sort()
    if not scored:
        raise SystemExit("no scored turns with debug info")

    # equal-count duration bands
    n = len(scored)
    edges = [scored[i * n // args.n_bands][0] for i in range(args.n_bands)] + [float("inf")]

    def band_of(sp: float) -> int:
        for i in range(args.n_bands):
            if edges[i] <= sp < edges[i + 1]:
                return i
        return args.n_bands - 1

    same_by_band = collections.defaultdict(list)
    for sp, s, is_imp, _ in scored:
        if not is_imp:
            same_by_band[band_of(sp)].append(s)

    events = collections.defaultdict(list)
    for t, l in labels.items():
        if l["event_id"]:
            events[l["event_id"]].append(t)
    n_events = len(events)

    def measure(thr_fn):
        fp = same = 0
        for sp, s, is_imp, _ in scored:
            if is_imp:
                continue
            same += 1
            fp += s >= thr_fn(sp)
        caught = 0
        for tids in events.values():
            hit = False
            for t in tids:
                r = res.get(t, {})
                if r.get("status") == "scored" and t in dbg:
                    hit |= r["mismatch_score"] >= thr_fn(dbg[t].get("speech_s", 0.0))
            caught += hit
        return fp / same if same else 0.0, caught / n_events, fp, caught

    all_same = [s for _, s, is_imp, _ in scored if not is_imp]
    best = {}
    for i in range(1, 401):
        alpha = args.fpr_limit * 2 * i / 400          # 0 .. 2x the budget
        flat_t = thr_for(all_same, alpha)
        band_t = {b: thr_for(v, alpha) for b, v in same_by_band.items()}
        for name, fn in (
            ("flat", lambda sp, t=flat_t: t),
            ("banded", lambda sp, bt=band_t: bt.get(band_of(sp), float("inf"))),
        ):
            fpr, rec, fp, caught = measure(fn)
            if fpr <= args.fpr_limit and rec > best.get(name, (0,))[0]:
                best[name] = (rec, fpr, fp, caught, alpha, flat_t if name == "flat" else band_t)

    print(f"{n_events} events, {len(all_same)} scored same-speaker turns, "
          f"FPR budget {args.fpr_limit:.1%}\n")
    for name in ("flat", "banded"):
        if name not in best:
            print(f"  {name:7s} no operating point satisfies the budget")
            continue
        rec, fpr, fp, caught, alpha, thr = best[name]
        print(f"  {name:7s} recall {rec:.3f} ({caught}/{n_events})  "
              f"FPR {fpr:.4f} ({fp} turns)  alpha {alpha:.4f}")
        if name == "banded":
            print("           band thresholds:")
            for b in sorted(thr):
                lo, hi = edges[b], edges[b + 1]
                span = f"{lo:.2f}s+" if hi == float("inf") else f"{lo:.2f}-{hi:.2f}s"
                print(f"             {span:>14}  {thr[b]:.3f}  (n={len(same_by_band[b])})")

    if "flat" in best and "banded" in best:
        d = best["banded"][0] - best["flat"][0]
        print(f"\n  headroom from duration conditioning alone: {d:+.3f} "
              f"({best['banded'][3] - best['flat'][3]:+d} events)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())