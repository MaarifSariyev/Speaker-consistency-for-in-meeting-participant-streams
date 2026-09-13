#!/usr/bin/env python3
"""Can the system detect its own crosstalk problem without the labels?

    python scripts/overlap_proxy.py --data data/dev --results out/dev_b2.jsonl \
        --debug out/dbg_dev_b2.jsonl --split dev

Annotated overlap explains where the false-positive budget goes, but it comes
from the reference RTTMs and is not available at inference time. A usable fix
needs a signal computed from the audio itself.

Candidate: chunk dispersion. A turn is scored as several 3 s chunks; when one
voice occupies the whole turn, those chunks agree, and when a second voice takes
part of it, they disagree. `cos_max - cos_min` is already recorded per turn.

Part 1 asks whether dispersion tracks annotated overlap.
Part 2 measures the oracle ceiling of conditioning on duration AND overlap
together, so the two-feature target can be compared against the duration-only
ceiling (+0.351) before any of it is implemented.
"""
from __future__ import annotations

import argparse
import json
import statistics as st
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from overlap_audit import overlap_ratio, parse_rttm  # noqa: E402


def rank(xs: list[float]) -> list[float]:
    order = sorted(range(len(xs)), key=lambda i: xs[i])
    r = [0.0] * len(xs)
    i = 0
    while i < len(order):
        j = i
        while j + 1 < len(order) and xs[order[j + 1]] == xs[order[i]]:
            j += 1
        avg = (i + j) / 2
        for k in range(i, j + 1):
            r[order[k]] = avg
        i = j + 1
    return r


def spearman(a: list[float], b: list[float]) -> float:
    ra, rb = rank(a), rank(b)
    ma, mb = st.mean(ra), st.mean(rb)
    num = sum((x - ma) * (y - mb) for x, y in zip(ra, rb, strict=True))
    da = sum((x - ma) ** 2 for x in ra) ** 0.5
    db = sum((y - mb) ** 2 for y in rb) ** 0.5
    return num / (da * db) if da and db else 0.0


def thr_for(xs: list[float], alpha: float) -> float:
    if not xs:
        return float("inf")
    desc = sorted(xs, reverse=True)
    k = int(alpha * len(desc))
    return (desc[0] if k == 0 else desc[k - 1]) + 1e-9


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--data", default="data/dev")
    p.add_argument("--results", required=True)
    p.add_argument("--debug", required=True)
    p.add_argument("--split", default="dev")
    p.add_argument("--raw", default="data/raw")
    p.add_argument("--fpr-limit", type=float, default=0.01)
    args = p.parse_args()

    load = lambda f: {  # noqa: E731
        json.loads(l)["turn_id"]: json.loads(l)
        for l in Path(f).read_text().splitlines() if l.strip()
    }
    labels = load(f"{args.data}/labels.jsonl")
    turns = load(f"{args.data}/turns.jsonl")
    res = load(args.results)
    dbg = load(args.debug)
    rttms = {p_.stem: parse_rttm(p_) for p_ in (Path(args.raw) / "refs" / args.split).glob("*.rttm")}

    rows = []
    for tid, l in labels.items():
        r, d = res.get(tid, {}), dbg.get(tid, {})
        if r.get("status") != "scored" or "cos_min" not in d:
            continue
        segs = rttms.get(l["source_meeting"])
        if segs is None:
            continue
        s = l["source_start_s"]
        e = s + turns[tid]["duration_ms"] / 1000
        rows.append(
            {
                "overlap": overlap_ratio(segs, s, e, l["true_speaker"]),
                "speech": d.get("speech_s", 0.0),
                "spread": d["cos_max"] - d["cos_min"],
                "n_chunks": int(d.get("n_chunks", 1)),
                "score": r["mismatch_score"],
                "impostor": bool(l["event_id"]),
                "event": l["event_id"],
                "tid": tid,
            }
        )
    if not rows:
        raise SystemExit("no scored turns with chunk diagnostics")

    multi = [r for r in rows if r["n_chunks"] >= 2]
    print(f"{len(rows)} scored turns, {len(multi)} with 2+ chunks "
          f"({len(rows) - len(multi)} single-chunk turns have no dispersion)\n")

    print("part 1 — does chunk dispersion track annotated overlap?")
    print(f"  spearman(spread, overlap) = {spearman([r['spread'] for r in multi], [r['overlap'] for r in multi]):+.3f}")
    print(f"  spearman(spread, speech)  = {spearman([r['spread'] for r in multi], [r['speech'] for r in multi]):+.3f}")
    print()
    for lo, hi in [(0, 0.01), (0.01, 0.25), (0.25, 0.50), (0.50, 1.01)]:
        sub = [r for r in multi if lo <= r["overlap"] < hi]
        if len(sub) > 5:
            sp = sorted(r["spread"] for r in sub)
            print(f"  overlap {lo:.0%}-{hi:.0%}  n={len(sub):5d}  "
                  f"spread p50={st.median(sp):.3f}  p90={sp[int(.9*len(sp))-1]:.3f}")

    print("\npart 2 — oracle ceiling, duration x overlap (uses labels; upper bound only)")

    def dband(r):
        return 0 if r["speech"] < 2 else (1 if r["speech"] < 5 else 2)

    def obands(r):
        return 0 if r["overlap"] < 0.25 else (1 if r["overlap"] < 0.5 else 2)

    events = {}
    for r in rows:
        if r["impostor"]:
            events.setdefault(r["event"], []).append(r)
    n_events = len({l["event_id"] for l in labels.values() if l["event_id"]})
    same = [r for r in rows if not r["impostor"]]

    def run(cell_fn, alpha):
        groups = {}
        for r in same:
            groups.setdefault(cell_fn(r), []).append(r["score"])
        thr = {k: thr_for(v, alpha) for k, v in groups.items()}
        fp = sum(1 for r in same if r["score"] >= thr.get(cell_fn(r), float("inf")))
        caught = sum(
            1 for rs in events.values()
            if any(r["score"] >= thr.get(cell_fn(r), float("inf")) for r in rs)
        )
        return fp / len(same), caught / n_events, fp, caught

    for name, fn in (
        ("flat", lambda r: 0),
        ("duration only", dband),
        ("overlap only", obands),
        ("duration x overlap", lambda r: (dband(r), obands(r))),
    ):
        best = None
        for i in range(1, 401):
            alpha = args.fpr_limit * 2 * i / 400
            fpr, rec, fp, caught = run(fn, alpha)
            if fpr <= args.fpr_limit and (best is None or rec > best[1]):
                best = (fpr, rec, fp, caught)
        if best:
            fpr, rec, fp, caught = best
            print(f"  {name:20s} recall {rec:.3f} ({caught}/{n_events})  FPR {fpr:.4f} ({fp} turns)")
        else:
            print(f"  {name:20s} no operating point within the budget")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())