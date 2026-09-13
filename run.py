#!/usr/bin/env python3
"""Speaker-consistency inference.

    python run.py --input turns.jsonl --output results.jsonl --threshold 0.5
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from collections import Counter
from pathlib import Path

from meeting_guard import (
    FileAudioProvider,
    Pipeline,
    build_embedder,
    load_config,
    read_turns,
)
from meeting_guard.schemas import Status


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--input", required=True, help="turns.jsonl (one turn per line)")
    p.add_argument("--output", required=True, help="results.jsonl (one row per input turn)")
    p.add_argument(
        "--threshold",
        type=float,
        default=None,
        help="decision threshold on mismatch_score; overrides config (default 0.5)",
    )
    p.add_argument("--config", default=None, help="YAML/JSON config; omitted = documented defaults")
    p.add_argument("--embedder", default=None, help="dummy | redimnet | ecapa")
    p.add_argument("--debug-out", default=None, help="optional JSONL with per-turn diagnostics")
    p.add_argument("--limit", type=int, default=None, help="process only the first N turns")
    return p.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    cfg = load_config(args.config)
    in_path = Path(args.input)
    if not in_path.exists():
        raise SystemExit(
            f"input file not found: {in_path}\n"
            f"generate a smoke dataset first: python scripts/make_smoke_dataset.py --out data/smoke"
        )
    if args.threshold is not None:
        cfg.policy.threshold = args.threshold
    if args.embedder is not None:
        cfg.embedder = args.embedder

    in_path = Path(args.input)
    audio = FileAudioProvider(base_dir=in_path.parent, sample_rate=cfg.sample_rate)
    embedder = build_embedder(cfg.embedder, **cfg.embedder_args)
    pipe = Pipeline(cfg, embedder, audio)

    turns = read_turns(in_path)
    counts: Counter[str] = Counter()
    total_audio_ms = 0
    out_path = Path(args.output)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    debug_fh = open(args.debug_out, "w", encoding="utf-8") if args.debug_out else None

    t0 = time.perf_counter()
    n = 0
    # Results are written and flushed one turn at a time: an earlier row is
    # physically on disk before the next turn is read.
    with out_path.open("w", encoding="utf-8") as fh:
        for i, turn in enumerate(turns):
            if args.limit is not None and i >= args.limit:
                break
            res = pipe.process(turn)
            fh.write(json.dumps(res.to_dict(), ensure_ascii=False) + "\n")
            fh.flush()
            if debug_fh:
                debug_fh.write(
                    json.dumps({"turn_id": turn.turn_id, **res.debug}, ensure_ascii=False) + "\n"
                )
            counts[res.status.value] += 1
            counts["flagged"] += int(res.flag)
            total_audio_ms += turn.duration_ms
            n += 1
    elapsed = time.perf_counter() - t0
    if debug_fh:
        debug_fh.close()

    enrolled = sum(1 for s in pipe.enrollment.all_states() if s.enrolled)
    n_parts = len(pipe.enrollment.all_states())
    audio_s = total_audio_ms / 1000
    summary = {
        "turns": n,
        "status_counts": {k: v for k, v in counts.items() if k != "flagged"},
        "flagged_turns": counts["flagged"],
        "participants_seen_in_last_meeting": n_parts,
        "enrolled_in_last_meeting": enrolled,
        "embedder": getattr(embedder, "name", cfg.embedder),
        "threshold": cfg.policy.threshold,
        "wall_clock_s": round(elapsed, 2),
        "audio_s": round(audio_s, 1),
        "rtf": round(elapsed / audio_s, 4) if audio_s else None,
    }
    print(json.dumps(summary, indent=2), file=sys.stderr)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
