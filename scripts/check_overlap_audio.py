#!/usr/bin/env python3
"""Does the audio detector see what the timestamps miss?

    python scripts/check_overlap_audio.py --data data/dev --split dev \
        --results out/dev_r2_t77.jsonl --debug out/dbg_dev_r2_t77.jsonl --n 150

Runs on a sample before committing to a full 15-minute pass, and answers three
questions:

1. Does `audio_overlap` track the annotated overlap better than the causal
   timestamp estimate does? Chunk dispersion was tried for this and rejected at
   Spearman +0.18, so the bar is set.
2. Does it fire on the turns where the causal estimate is blind — annotated
   overlap high, causal overlap 0.00? That subset is the reason for round 3.
3. What does it cost? Real-time factor is reported so the trade is explicit.

The sample is stratified: every blind-spot turn available, then a random
remainder, so the case that matters is not left to chance.
"""
from __future__ import annotations

import argparse
import json
import random
import statistics as st
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from meeting_guard.audio import load_wav, resample  # noqa: E402
from meeting_guard.overlap_audio import AudioOverlapDetector, OverlapAudioConfig  # noqa: E402
from scripts.overlap_audit import overlap_ratio, parse_rttm  # noqa: E402


def spearman(a, b) -> float:
    def rank(xs):
        order = sorted(range(len(xs)), key=lambda i: xs[i])
        r = [0.0] * len(xs)
        i = 0
        while i < len(order):
            j = i
            while j + 1 < len(order) and xs[order[j + 1]] == xs[order[i]]:
                j += 1
            for k in range(i, j + 1):
                r[order[k]] = (i + j) / 2
            i = j + 1
        return r

    ra, rb = rank(a), rank(b)
    ma, mb = st.mean(ra), st.mean(rb)
    num = sum((x - ma) * (y - mb) for x, y in zip(ra, rb, strict=True))
    da = sum((x - ma) ** 2 for x in ra) ** 0.5
    db = sum((y - mb) ** 2 for y in rb) ** 0.5
    return num / (da * db) if da and db else 0.0


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--data", default="data/dev")
    p.add_argument("--split", default="dev")
    p.add_argument("--raw", default="data/raw")
    p.add_argument("--results", required=True)
    p.add_argument("--debug", required=True)
    p.add_argument("--n", type=int, default=150)
    p.add_argument("--model", default="pyannote/segmentation-3.0")
    p.add_argument("--seed", type=int, default=5)
    args = p.parse_args()

    load = lambda f: {  # noqa: E731
        json.loads(l)["turn_id"]: json.loads(l)
        for l in Path(f).read_text().splitlines() if l.strip()
    }
    labels = load(f"{args.data}/labels.jsonl")
    turns = load(f"{args.data}/turns.jsonl")
    res = load(args.results)
    dbg = load(args.debug)
    rttms = {q.stem: parse_rttm(q) for q in (Path(args.raw) / "refs" / args.split).glob("*.rttm")}

    pool = []
    for tid, l in labels.items():
        d, r = dbg.get(tid, {}), res.get(tid, {})
        if r.get("status") != "scored" or "overlap" not in d:
            continue
        segs = rttms.get(l["source_meeting"])
        if segs is None:
            continue
        s = l["source_start_s"]
        e = s + turns[tid]["duration_ms"] / 1000
        ann = overlap_ratio(segs, s, e, l["true_speaker"])
        pool.append({"tid": tid, "ann": ann, "causal": d["overlap"],
                     "path": Path(args.data) / turns[tid]["audio_path"],
                     "score": r["mismatch_score"], "impostor": bool(l["event_id"])})

    blind = [r for r in pool if r["ann"] >= 0.5 and r["causal"] < 0.05]
    rest = [r for r in pool if r not in blind]
    rng = random.Random(args.seed)
    rng.shuffle(rest)
    sample = blind[: args.n // 2] + rest[: args.n - len(blind[: args.n // 2])]
    print(f"{len(pool)} scored turns available, {len(blind)} in the causal blind spot "
          f"(annotated >= 0.5, causal < 0.05)")
    print(f"sampling {len(sample)}: {len(blind[: args.n // 2])} blind-spot + "
          f"{len(sample) - len(blind[: args.n // 2])} random\n")

    det = AudioOverlapDetector(OverlapAudioConfig(enabled=True, model=args.model))
    t0 = time.perf_counter()
    audio_s = 0.0
    for r in sample:
        x, sr = load_wav(r["path"])
        x = resample(x, sr, 16000)
        audio_s += len(x) / 16000
        r["audio"] = det.ratio(x, 16000)
    elapsed = time.perf_counter() - t0

    ann = [r["ann"] for r in sample]
    print("correlation with annotated overlap")
    print(f"  causal timestamps : {spearman([r['causal'] for r in sample], ann):+.3f}")
    print(f"  audio detector    : {spearman([r['audio'] for r in sample], ann):+.3f}")
    print("  (chunk dispersion, rejected in round 1, scored +0.182)\n")

    if blind:
        b = [r for r in sample if r in blind]
        print(f"blind-spot turns (n={len(b)}): annotated overlap >= 0.5, causal 0.00")
        print(f"  audio detector median {st.median([r['audio'] for r in b]):.3f}  "
              f"mean {np.mean([r['audio'] for r in b]):.3f}")
        fired = sum(1 for r in b if r["audio"] >= 0.25)
        print(f"  fires (>= 0.25) on {fired}/{len(b)} ({fired/len(b):.0%})\n")

    clean = [r for r in sample if r["ann"] < 0.1]
    if clean:
        print(f"genuinely clean turns (n={len(clean)}): annotated overlap < 0.1")
        false_fire = sum(1 for r in clean if r["audio"] >= 0.25)
        print(f"  audio detector median {st.median([r['audio'] for r in clean]):.3f}  "
              f"false fires {false_fire}/{len(clean)} ({false_fire/len(clean):.0%})\n")

    print(f"cost: {elapsed:.1f}s for {audio_s:.0f}s of audio  ->  RTF {elapsed/audio_s:.4f}")
    print("  (embedder alone measured 0.046; the full pipeline adds this on top)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())