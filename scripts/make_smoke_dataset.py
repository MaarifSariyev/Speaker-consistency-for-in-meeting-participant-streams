#!/usr/bin/env python3
"""Write a tiny synthetic dataset so run.py and evaluate.py can be exercised end
to end before any real corpus is downloaded.

    python scripts/make_smoke_dataset.py --out data/smoke

This is scaffolding for wiring, not evidence. Real development data comes from
scripts/build_dataset.py (AMI / Earnings / distant-mic sessions).
"""
from __future__ import annotations

import argparse
import json
import sys
import wave
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from tests.synthetic import SR, make_meeting, speaker_audio  # noqa: E402

SCENARIOS = {
    # participant -> [(true speaker, duration seconds), ...]
    "m_smoke_1": {
        "p1": [("A", 6), ("A", 5), ("A", 4), ("A", 3), ("B", 5), ("B", 4), ("B", 6)],
        "p2": [("C", 5), ("C", 6), ("C", 4), ("C", 5), ("C", 3), ("C", 4), ("C", 5)],
        "p3": [("D", 4), ("D", 7), ("D", 3), ("D", 0.3), ("D", 5), ("D", 4), ("D", 6)],
    },
    "m_smoke_2": {
        "p1": [("E", 7), ("E", 6), ("E", 5), ("E", 4), ("E", 5), ("E", 6)],
        "p2": [("F", 6), ("F", 5), ("G", 4), ("G", 5), ("F", 6), ("F", 4)],
    },
}
SOURCE = "synthetic_smoke"


def write_wav(path: Path, x: np.ndarray, sr: int = SR) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    pcm = np.clip(x, -1.0, 1.0)
    with wave.open(str(path), "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(sr)
        wf.writeframes((pcm * 32767).astype("<i2").tobytes())


def main() -> int:
    p = argparse.ArgumentParser()
    p.add_argument("--out", default="data/smoke")
    args = p.parse_args()
    out = Path(args.out)

    all_turns, all_labels = [], []
    for meeting_id, plan in SCENARIOS.items():
        turns, speaker_of, duration_of = make_meeting(meeting_id, plan)
        for t in turns:
            write_wav(out / t.audio_path, speaker_audio(speaker_of[t.turn_id], t.turn_id, duration_of[t.turn_id]))
            all_turns.append(
                {
                    "meeting_id": t.meeting_id,
                    "participant_id": t.participant_id,
                    "turn_id": t.turn_id,
                    "start_time_ms": t.start_time_ms,
                    "duration_ms": t.duration_ms,
                    "audio_path": t.audio_path,
                }
            )
            all_labels.append(
                {
                    "turn_id": t.turn_id,
                    "true_speaker": speaker_of[t.turn_id],
                    "source": SOURCE,
                    "event_id": None,
                }
            )

    (out / "turns.jsonl").write_text("\n".join(json.dumps(o) for o in all_turns) + "\n", encoding="utf-8")
    (out / "labels.jsonl").write_text("\n".join(json.dumps(o) for o in all_labels) + "\n", encoding="utf-8")
    print(f"wrote {len(all_turns)} turns to {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
