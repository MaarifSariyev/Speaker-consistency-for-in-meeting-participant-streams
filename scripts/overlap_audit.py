#!/usr/bin/env python3
"""How much of each turn is somebody else talking?

    python scripts/overlap_audit.py --data data/dev --results out/dev_b2.jsonl \
        --debug out/dbg_dev_b2.jsonl --split dev

`Mix-Headset` carries all four close-talk microphones, so a turn cut from it
contains whatever else was being said at that moment. When a short interjection
is annotated while somebody else talks continuously, the cut audio is dominated
by the other voice: the label is correct, the audio is not representative, and a
high mismatch score is the acoustically right answer to the wrong question.

This measures that directly from the reference annotations -- no listening, no
model. For every turn, the overlap ratio is the fraction of the turn's span
occupied by other speakers' annotated speech in the source recording.

Reported against mismatch score and against false-positive status, so the effect
can be sized rather than asserted.
"""
from __future__ import annotations

import argparse
import collections
import json
import statistics as st
from pathlib import Path


def parse_rttm(path: Path):
    segs = []
    for line in path.read_text().splitlines():
        f = line.split()
        if len(f) >= 8 and f[0] == "SPEAKER":
            start, dur = float(f[3]), float(f[4])
            segs.append((start, start + dur, f[7]))
    return segs


def overlap_ratio(segs, start: float, end: float, speaker: str) -> float:
    """Fraction of [start, end] covered by speech from anyone other than `speaker`."""
    span = end - start
    if span <= 0:
        return 0.0
    covered: list[tuple[float, float]] = []
    for s, e, spk in segs:
        if spk == speaker or e <= start or s >= end:
            continue
        covered.append((max(s, start), min(e, end)))
    if not covered:
        return 0.0
    covered.sort()
    total, cur_s, cur_e = 0.0, *covered[0]
    for s, e in covered[1:]:
        if s > cur_e:
            total += cur_e - cur_s
            cur_s, cur_e = s, e
        else:
            cur_e = max(cur_e, e)
    total += cur_e - cur_s
    return total / span


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--data", default="data/dev")
    p.add_argument("--results", required=True)
    p.add_argument("--debug", required=True)
    p.add_argument("--split", default="dev")
    p.add_argument("--raw", default="data/raw")
    p.add_argument("--threshold", type=float, default=0.4987)
    args = p.parse_args()

    labels = {
        json.loads(l)["turn_id"]: json.loads(l)
        for l in Path(f"{args.data}/labels.jsonl").read_text().splitlines() if l.strip()
    }
    turns = {
        json.loads(l)["turn_id"]: json.loads(l)
        for l in Path(f"{args.data}/turns.jsonl").read_text().splitlines() if l.strip()
    }
    res = {
        json.loads(l)["turn_id"]: json.loads(l)
        for l in Path(args.results).read_text().splitlines() if l.strip()
    }

    rttms: dict[str, list] = {}
    ref_dir = Path(args.raw) / "refs" / args.split
    for path in ref_dir.glob("*.rttm"):
        rttms[path.stem] = parse_rttm(path)
    if not rttms:
        raise SystemExit(f"no RTTMs in {ref_dir}")

    rows = []
    for tid, l in labels.items():
        r = res.get(tid, {})
        if r.get("status") != "scored":
            continue
        segs = rttms.get(l["source_meeting"])
        if segs is None:
            continue
        start = l["source_start_s"]
        end = start + turns[tid]["duration_ms"] / 1000
        ratio = overlap_ratio(segs, start, end, l["true_speaker"])
        rows.append((ratio, r["mismatch_score"], bool(l["event_id"]), l["source"], tid))

    if not rows:
        raise SystemExit("no scored turns matched to reference annotations")

    same = [r for r in rows if not r[2]]
    print(f"{len(rows)} scored turns  ({len(same)} same-speaker)\n")

    print("same-speaker turns, by how much of the span another speaker occupies:")
    bands = [(0, 0.01), (0.01, 0.10), (0.10, 0.25), (0.25, 0.50), (0.50, 1.01)]
    for lo, hi in bands:
        sub = [r for r in same if lo <= r[0] < hi]
        if not sub:
            continue
        scores = [r[1] for r in sub]
        fp = sum(1 for r in sub if r[1] >= args.threshold)
        print(f"  overlap {lo:.0%}-{hi:.0%}  n={len(sub):5d}  "
              f"score p50={st.median(scores):.3f}  p95={sorted(scores)[int(.95*len(scores))-1]:.3f}  "
              f"flagged={fp:3d} ({fp/len(sub):.2%})")

    fps = [r for r in same if r[1] >= args.threshold]
    if fps:
        print(f"\nfalse positives at threshold {args.threshold}: n={len(fps)}")
        print(f"  median overlap ratio  {st.median([r[0] for r in fps]):.3f}")
        print(f"  vs all same-speaker   {st.median([r[0] for r in same]):.3f}")
        heavy = sum(1 for r in fps if r[0] >= 0.25)
        print(f"  with >=25% overlap    {heavy}/{len(fps)} ({heavy/len(fps):.0%})")

    print("\nby class, same-speaker turns:")
    by_cls = collections.defaultdict(list)
    for r in same:
        by_cls[r[3]].append(r[0])
    for cls, v in sorted(by_cls.items()):
        print(f"  {cls:28s} n={len(v):5d}  median overlap {st.median(v):.3f}")

    print("\nworst-overlap false positives (listen to these):")
    for ratio, score, _, cls, tid in sorted(fps, key=lambda r: -r[0])[:10]:
        print(f"  overlap {ratio:.2f}  score {score:.3f}  {tid}  {turns[tid]['audio_path']}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())