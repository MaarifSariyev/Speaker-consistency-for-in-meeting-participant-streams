#!/usr/bin/env python3
"""Scoring harness. Built before the system, so no metric is invented after the fact.

    python scripts/evaluate.py --turns data/eval/turns.jsonl \
        --labels data/eval/labels.jsonl --results out/results.jsonl

labels.jsonl, one object per turn (never an inference input):

    {"turn_id": "t1", "true_speaker": "AMI_IS1000a_A",
     "source": "constructed_within_session", "event_id": null}

`true_speaker` is the only required field beyond turn_id. Events are derived:
the participant's owner is the true speaker of their first turn, and every
maximal run of turns by anyone else is one speaker-change event. An explicit
`event_id` overrides the derivation.

Undefined metrics are reported as "unavailable", never as zero.
"""
from __future__ import annotations

import argparse
import json
import statistics
import sys
from collections import defaultdict
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from meeting_guard.schemas import read_results, read_turns  # noqa: E402

UNAVAILABLE = "unavailable"


def load_labels(path: Path) -> dict[str, dict]:
    out = {}
    with path.open(encoding="utf-8") as fh:
        for line in fh:
            if line.strip():
                obj = json.loads(line)
                out[obj["turn_id"]] = obj
    return out


def build_events(turns, labels) -> tuple[list[dict], dict[str, str]]:
    """Derive per-participant owner and the list of change events."""
    streams = defaultdict(list)
    for t in turns:
        streams[t.key].append(t)

    owners: dict[tuple[str, str], str] = {}
    events: list[dict] = []
    for key, seq in streams.items():
        seq.sort(key=lambda t: (t.start_time_ms, t.turn_id))
        speakers = [labels[t.turn_id]["true_speaker"] for t in seq]
        owner = speakers[0]
        owners[key] = owner
        current: dict | None = None
        for t, spk in zip(seq, speakers, strict=True):
            explicit = labels[t.turn_id].get("event_id")
            if spk != owner:
                same_event = (
                    current is not None
                    and (explicit is None or explicit == current["event_id"])
                    and current["speaker"] == spk
                )
                if not same_event:
                    if current:
                        events.append(current)
                    current = {
                        "event_id": explicit or f"{key[0]}|{key[1]}|{t.turn_id}",
                        "meeting_id": key[0],
                        "participant_id": key[1],
                        "speaker": spk,
                        "owner": owner,
                        "onset_ms": t.start_time_ms,
                        "turn_ids": [],
                        "source": labels[t.turn_id].get("source", "unspecified"),
                    }
                current["turn_ids"].append(t.turn_id)
            elif current:
                events.append(current)
                current = None
        if current:
            events.append(current)
    return events, {f"{k[0]}|{k[1]}": v for k, v in owners.items()}


def evaluate(turns, labels, results, threshold: float | None):
    by_id = {r["turn_id"]: r for r in results}
    turn_by_id = {t.turn_id: t for t in turns}
    events, owners = build_events(turns, labels)

    def flagged(turn_id: str) -> bool:
        row = by_id.get(turn_id)
        if row is None:
            return False
        if threshold is None:
            return bool(row["flag"])
        return row["mismatch_score"] is not None and row["mismatch_score"] >= threshold

    # ---- false-positive rate over scored, verified same-speaker turns ---- #
    same_scored = fp = 0
    for t in turns:
        row = by_id.get(t.turn_id)
        if row is None or row["status"] != "scored":
            continue
        if labels[t.turn_id]["true_speaker"] != owners[f"{t.meeting_id}|{t.participant_id}"]:
            continue
        same_scored += 1
        fp += int(flagged(t.turn_id))

    # ---- event recall; skipped or unenrolled events still count as misses ---- #
    caught, delays = 0, []
    per_source: dict[str, list[int]] = defaultdict(list)
    misses = []
    for ev in events:
        hit_turns = [tid for tid in ev["turn_ids"] if flagged(tid)]
        per_source[ev["source"]].append(int(bool(hit_turns)))
        if hit_turns:
            caught += 1
            first = min(hit_turns, key=lambda tid: turn_by_id[tid].start_time_ms)
            delays.append(turn_by_id[first].end_time_ms - ev["onset_ms"])
        else:
            statuses = sorted({by_id.get(t, {}).get("status", "absent") for t in ev["turn_ids"]})
            misses.append({"event_id": ev["event_id"], "n_turns": len(ev["turn_ids"]), "statuses": statuses})

    # ---- coverage ---- #
    streams = {t.key for t in turns}
    scored_streams = {
        (r["meeting_id"], r["participant_id"]) for r in results if r["status"] == "scored"
    }
    n_scored_turns = sum(1 for r in results if r["status"] == "scored")

    # ---- time to fingerprint ---- #
    ttf = []
    first_turn = {}
    first_scored = {}
    for t in sorted(turns, key=lambda t: (t.meeting_id, t.start_time_ms)):
        first_turn.setdefault(t.key, t.start_time_ms)
        row = by_id.get(t.turn_id)
        if row is not None and row["status"] == "scored":
            first_scored.setdefault(t.key, t.start_time_ms)
    for key, start in first_scored.items():
        ttf.append(start - first_turn[key])

    def med(xs):
        return round(statistics.median(xs) / 1000, 2) if xs else UNAVAILABLE

    return {
        "threshold": threshold if threshold is not None else "as-submitted",
        "event_recall": round(caught / len(events), 4) if events else UNAVAILABLE,
        "events_total": len(events),
        "events_caught": caught,
        "turn_fpr": round(fp / same_scored, 5) if same_scored else UNAVAILABLE,
        "false_positive_turns": fp,
        "scored_same_speaker_turns": same_scored,
        "coverage_participants": round(len(scored_streams) / len(streams), 4) if streams else UNAVAILABLE,
        "coverage_turns": round(n_scored_turns / len(turns), 4) if turns else UNAVAILABLE,
        "time_to_fingerprint_median_s": med(ttf),
        "detection_delay_median_s": med(delays),
        "recall_by_source": {
            k: {"n": len(v), "recall": round(sum(v) / len(v), 4)} for k, v in sorted(per_source.items())
        },
        "missed_events": misses,
    }


def sweep(turns, labels, results, fpr_limit: float, n_points: int = 60):
    scores = sorted({r["mismatch_score"] for r in results if r["mismatch_score"] is not None})
    if not scores:
        return [], None

    # FPR is monotone non-increasing in the threshold, so the best operating
    # point is the LOWEST threshold that still satisfies the limit. Bisect for it
    # instead of hoping a coarse grid lands on it.
    def fpr_at(thr):
        m = evaluate(turns, labels, results, thr)
        return (m["turn_fpr"] if m["turn_fpr"] != UNAVAILABLE else 0.0), m

    lo, hi = scores[0], scores[-1]
    best = None
    for _ in range(24):
        mid = 0.5 * (lo + hi)
        f, m = fpr_at(mid)
        if f <= fpr_limit:
            best, hi = m, mid
        else:
            lo = mid

    # a reporting curve, coarse on purpose: the operating point comes from the bisection
    step = max(1, len(scores) // n_points)
    rows = [evaluate(turns, labels, results, t) for t in sorted(set(scores[::step] + [scores[-1]]))]
    return rows, best


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--turns", required=True)
    p.add_argument("--labels", required=True)
    p.add_argument("--results", required=True)
    p.add_argument("--fpr-limit", type=float, default=0.01)
    p.add_argument("--json-out", default=None)
    args = p.parse_args()

    turns = list(read_turns(args.turns))
    labels = load_labels(Path(args.labels))
    results = read_results(args.results)

    missing = [t.turn_id for t in turns if t.turn_id not in labels]
    if missing:
        raise SystemExit(f"{len(missing)} turns have no label, e.g. {missing[:3]}")

    result_ids = {r["turn_id"] for r in results}
    turn_ids = {t.turn_id for t in turns}
    if not (overlap := result_ids & turn_ids):
        raise SystemExit(
            f"results file has no turn_id in common with {args.turns} -- wrong results file?"
        )
    if len(overlap) < len(turn_ids):
        print(
            f"warning: {len(turn_ids) - len(overlap)} of {len(turn_ids)} turns have no result row",
            file=sys.stderr,
        )

    if any((r.get("reason") or "").startswith("sequential") for r in results):
        print(
            "note: results contain sequential (CUSUM) decisions, so the score sweep "
            "below is only indicative -- re-run run.py per threshold for the real curve",
            file=sys.stderr,
        )

    submitted = evaluate(turns, labels, results, None)
    rows, best = sweep(turns, labels, results, args.fpr_limit)

    print("=== submitted default threshold ===")
    print(json.dumps({k: v for k, v in submitted.items() if k != "missed_events"}, indent=2))
    print(f"\n=== best operating point at FPR <= {args.fpr_limit:.1%} ===")
    if best is None:
        print("no threshold satisfies the FPR limit with a defined recall")
    else:
        print(
            json.dumps(
                {
                    "threshold": best["threshold"],
                    "event_recall": best["event_recall"],
                    "turn_fpr": best["turn_fpr"],
                    "events_caught": f"{best['events_caught']}/{best['events_total']}",
                    "detection_delay_median_s": best["detection_delay_median_s"],
                },
                indent=2,
            )
        )
    print(f"\nmissed events at submitted threshold: {len(submitted['missed_events'])}")

    if args.json_out:
        Path(args.json_out).write_text(
            json.dumps({"submitted": submitted, "sweep": rows, "best": best}, indent=2),
            encoding="utf-8",
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
