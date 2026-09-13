"""Deterministic fake meetings, so tests need neither audio nor model weights."""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from meeting_guard.schemas import Turn

SR = 16000


def speaker_audio(speaker: str, turn_id: str, duration_s: float, sr: int = SR) -> np.ndarray:
    """A speaker-specific harmonic stack plus turn-specific noise."""
    spk_seed = abs(hash(("spk", speaker))) % (2**31)
    turn_seed = abs(hash(("turn", turn_id))) % (2**31)
    spk_rng = np.random.default_rng(spk_seed)
    turn_rng = np.random.default_rng(turn_seed)

    f0 = 90.0 + spk_rng.uniform(0, 130)
    weights = spk_rng.uniform(0.2, 1.0, size=8)
    t = np.arange(int(duration_s * sr), dtype=np.float32) / sr
    sig = np.zeros_like(t)
    for k, w in enumerate(weights, start=1):
        sig += w * np.sin(2 * np.pi * f0 * k * t + spk_rng.uniform(0, 6.28))
    sig /= np.abs(sig).max() + 1e-9
    # amplitude envelope so the energy VAD sees speech-like structure
    env = 0.5 + 0.5 * np.sin(2 * np.pi * 3.0 * t + turn_rng.uniform(0, 6.28))
    sig = sig * env * 0.6 + turn_rng.normal(0, 0.005, size=t.shape).astype(np.float32)
    return sig.astype(np.float32)


@dataclass
class SyntheticAudioProvider:
    """Serves audio from an in-memory turn_id -> speaker map."""

    speaker_of: dict[str, str]
    duration_of: dict[str, float]
    sample_rate: int = SR

    def load(self, turn) -> np.ndarray:  # noqa: ANN001
        return speaker_audio(
            self.speaker_of[turn.turn_id], turn.turn_id, self.duration_of[turn.turn_id], self.sample_rate
        )


def make_meeting(
    meeting_id: str,
    plan: dict[str, list[tuple[str, float]]],
    start_ms: int = 0,
) -> tuple[list[Turn], dict[str, str], dict[str, float]]:
    """Build a chronological turn stream.

    `plan` maps participant_id -> [(true_speaker, duration_s), ...]. Turns from
    all participants are interleaved round-robin and timestamped in order, which
    is what the input contract guarantees.
    """
    columns = [(pid, list(seq)) for pid, seq in plan.items()]
    turns: list[Turn] = []
    speaker_of: dict[str, str] = {}
    duration_of: dict[str, float] = {}
    t_ms = start_ms
    idx = 0
    while any(seq for _, seq in columns):
        for pid, seq in columns:
            if not seq:
                continue
            speaker, dur_s = seq.pop(0)
            idx += 1
            turn_id = f"{meeting_id}_t{idx:04d}"
            dur_ms = int(dur_s * 1000)
            turns.append(
                Turn(
                    meeting_id=meeting_id,
                    participant_id=pid,
                    turn_id=turn_id,
                    start_time_ms=t_ms,
                    duration_ms=dur_ms,
                    audio_path=f"audio/{turn_id}.wav",
                )
            )
            speaker_of[turn_id] = speaker
            duration_of[turn_id] = dur_s
            t_ms += dur_ms + 400
    return turns, speaker_of, duration_of


def default_scenario() -> tuple[list[Turn], dict[str, str], dict[str, float]]:
    """Three participants: p1 hands over to another person, p2/p3 stay themselves."""
    plan = {
        "p1": [("A", 6.0), ("A", 5.0), ("A", 4.0), ("A", 3.0), ("B", 5.0), ("B", 4.0), ("B", 6.0)],
        "p2": [("C", 5.0), ("C", 6.0), ("C", 4.0), ("C", 5.0), ("C", 3.0), ("C", 4.0), ("C", 5.0)],
        "p3": [("D", 4.0), ("D", 7.0), ("D", 3.0), ("D", 0.3), ("D", 5.0), ("D", 4.0), ("D", 6.0)],
    }
    return make_meeting("m_synth_1", plan)
