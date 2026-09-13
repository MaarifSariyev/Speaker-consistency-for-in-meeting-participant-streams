"""Input/output contract for the speaker-consistency system.

The task fixes both schemas exactly, so they live in one place and every other
module depends on this file rather than on raw dicts.
"""
from __future__ import annotations

import json
from dataclasses import dataclass, field
from enum import Enum
from pathlib import Path
from typing import Any, Iterator, Optional


class Status(str, Enum):
    """Per-turn processing outcome, as required by the task."""

    ENROLLING = "enrolling"   # fingerprint not usable yet
    SCORED = "scored"         # a mismatch_score was produced
    SKIPPED = "skipped"       # deliberately not scored (too little speech, no speech, ...)
    ERROR = "error"           # audio could not be processed


REQUIRED_TURN_KEYS = (
    "meeting_id",
    "participant_id",
    "turn_id",
    "start_time_ms",
    "duration_ms",
    "audio_path",
)


@dataclass(frozen=True)
class Turn:
    meeting_id: str
    participant_id: str
    turn_id: str
    start_time_ms: int
    duration_ms: int
    audio_path: str
    words: Optional[list] = None

    @property
    def end_time_ms(self) -> int:
        return self.start_time_ms + self.duration_ms

    @property
    def key(self) -> tuple[str, str]:
        """Participant state is keyed per meeting; never across meetings."""
        return (self.meeting_id, self.participant_id)

    def resolve_audio(self, base_dir: Path) -> Path:
        """Paths in the input file are relative to the input file itself."""
        p = Path(self.audio_path)
        return p if p.is_absolute() else (base_dir / p)

    @classmethod
    def from_dict(cls, obj: dict[str, Any], line_no: int = -1) -> "Turn":
        missing = [k for k in REQUIRED_TURN_KEYS if k not in obj]
        if missing:
            raise ValueError(f"line {line_no}: missing keys {missing}")
        try:
            start = int(obj["start_time_ms"])
            dur = int(obj["duration_ms"])
        except (TypeError, ValueError) as exc:
            raise ValueError(f"line {line_no}: non-integer timestamps") from exc
        if dur < 0 or start < 0:
            raise ValueError(f"line {line_no}: negative start_time_ms/duration_ms")
        return cls(
            meeting_id=str(obj["meeting_id"]),
            participant_id=str(obj["participant_id"]),
            turn_id=str(obj["turn_id"]),
            start_time_ms=start,
            duration_ms=dur,
            audio_path=str(obj["audio_path"]),
            words=obj.get("words"),
        )


@dataclass
class Result:
    meeting_id: str
    participant_id: str
    turn_id: str
    status: Status
    mismatch_score: Optional[float] = None
    flag: bool = False
    reason: Optional[str] = None
    # Diagnostics: written to a side-car file, never to results.jsonl, so the
    # submitted output stays exactly as specified.
    debug: dict[str, Any] = field(default_factory=dict, repr=False)

    def to_dict(self) -> dict[str, Any]:
        score = self.mismatch_score
        if score is not None:
            score = round(float(score), 6)
            if not 0.0 <= score <= 1.0:
                raise ValueError(f"{self.turn_id}: mismatch_score {score} outside [0, 1]")
        if score is None and self.flag:
            raise ValueError(f"{self.turn_id}: flag must be false when unscored")
        return {
            "meeting_id": self.meeting_id,
            "participant_id": self.participant_id,
            "turn_id": self.turn_id,
            "status": self.status.value,
            "mismatch_score": score,
            "flag": bool(self.flag),
            "reason": self.reason,
        }

    @classmethod
    def from_turn(cls, turn: Turn, status: Status, **kw: Any) -> "Result":
        return cls(
            meeting_id=turn.meeting_id,
            participant_id=turn.participant_id,
            turn_id=turn.turn_id,
            status=status,
            **kw,
        )


def read_turns(path: str | Path) -> Iterator[Turn]:
    path = Path(path)
    with path.open("r", encoding="utf-8") as fh:
        for line_no, line in enumerate(fh, start=1):
            line = line.strip()
            if not line:
                continue
            yield Turn.from_dict(json.loads(line), line_no)


def write_results(path: str | Path, results: Iterator[Result]) -> int:
    """Stream results to disk as they are produced.

    Writing incrementally is not just an optimisation: it makes it structurally
    impossible for a later turn to rewrite an earlier row.
    """
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    n = 0
    with path.open("w", encoding="utf-8") as fh:
        for res in results:
            fh.write(json.dumps(res.to_dict(), ensure_ascii=False) + "\n")
            fh.flush()
            n += 1
    return n


def read_results(path: str | Path) -> list[dict[str, Any]]:
    with Path(path).open("r", encoding="utf-8") as fh:
        return [json.loads(l) for l in fh if l.strip()]
