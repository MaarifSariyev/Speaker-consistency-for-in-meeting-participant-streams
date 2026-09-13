"""Per-participant fingerprint state.

State is keyed by (meeting_id, participant_id) and never shared across
meetings. Everything here is append-only in time: a fingerprint is built from
turns already seen and is never revised using later audio.
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from .embedder import l2_normalise


@dataclass
class EnrollConfig:
    # Aggregated *speech* seconds required before a fingerprint is usable.
    # Measured by VAD, not by duration_ms -- an 8 s turn can hold 1 s of speech.
    min_speech_s: float = 10.0
    # Turns with less speech than this are skipped rather than scored: at 1% FPR
    # a 0.4 s backchannel carries almost no speaker evidence.
    min_turn_speech_s: float = 0.7
    # Cap on how much audio the fingerprint absorbs, so a talkative participant
    # does not get an arbitrarily strong model while others get none.
    max_enroll_chunks: int = 24
    # --- round-2 knob: reject/clean contaminated enrollment audio ---
    purity_check: bool = False
    purity_min_cos: float = 0.55
    # --- round-3 knob: slow adaptation to channel/loudness drift ---
    adapt_enabled: bool = False
    adapt_rate: float = 0.05
    adapt_max_mismatch: float = 0.25


@dataclass
class ParticipantState:
    meeting_id: str
    participant_id: str
    first_turn_ms: int | None = None
    enrolled_at_ms: int | None = None
    pending: list[np.ndarray] = field(default_factory=list)
    pending_speech_s: float = 0.0
    fingerprint: np.ndarray | None = None
    n_enroll_chunks: int = 0
    n_scored: int = 0
    cusum: float = 0.0
    dropped_enroll_chunks: int = 0

    @property
    def enrolled(self) -> bool:
        return self.fingerprint is not None

    def time_to_fingerprint_ms(self) -> int | None:
        if self.enrolled_at_ms is None or self.first_turn_ms is None:
            return None
        return self.enrolled_at_ms - self.first_turn_ms


def _purify(chunks: np.ndarray, min_cos: float) -> tuple[np.ndarray, int]:
    """Drop a minority cluster from the enrollment pool.

    If the earliest turns already contain two people, a mean centroid is a blend
    and every later turn scores mid-range: false positives on the real owner and
    misses on the impostor. Two-means on the chunk embeddings; if the clusters
    are far apart, keep the larger one.
    """
    if len(chunks) < 4:
        return chunks, 0
    sim = chunks @ chunks.T
    # Seed with the least similar pair, then assign by nearest seed.
    i, j = np.unravel_index(np.argmin(sim), sim.shape)
    if sim[i, j] >= min_cos:
        return chunks, 0
    a, b = chunks[i], chunks[j]
    for _ in range(5):
        assign = (chunks @ a) < (chunks @ b)
        if assign.all() or (~assign).all():
            return chunks, 0
        a = l2_normalise(chunks[~assign].mean(axis=0))[0]
        b = l2_normalise(chunks[assign].mean(axis=0))[0]
    keep = ~assign if (~assign).sum() >= assign.sum() else assign
    return chunks[keep], int((~keep).sum())


class EnrollmentManager:
    def __init__(self, cfg: EnrollConfig):
        self.cfg = cfg
        self._states: dict[tuple[str, str], ParticipantState] = {}
        self._meeting_id: str | None = None

    # -- meeting boundaries ------------------------------------------------- #
    def begin_meeting(self, meeting_id: str) -> None:
        """Reset all participant state. Called when a new meeting_id appears."""
        if meeting_id != self._meeting_id:
            self._states.clear()
            self._meeting_id = meeting_id

    def state(self, meeting_id: str, participant_id: str) -> ParticipantState:
        key = (meeting_id, participant_id)
        if key not in self._states:
            self._states[key] = ParticipantState(meeting_id, participant_id)
        return self._states[key]

    def all_states(self) -> list[ParticipantState]:
        return list(self._states.values())

    # -- enrollment --------------------------------------------------------- #
    def add_enrollment(
        self,
        st: ParticipantState,
        chunk_embs: np.ndarray,
        speech_s: float,
        turn_end_ms: int,
    ) -> bool:
        """Feed a turn into the fingerprint pool. Returns True if now enrolled."""
        cfg = self.cfg
        room = cfg.max_enroll_chunks - st.n_enroll_chunks
        if room > 0 and len(chunk_embs):
            st.pending.extend(chunk_embs[:room])
            st.n_enroll_chunks += min(room, len(chunk_embs))
        st.pending_speech_s += speech_s

        if st.pending_speech_s < cfg.min_speech_s or not st.pending:
            return False

        pool = np.stack(st.pending)
        if cfg.purity_check:
            pool, dropped = _purify(pool, cfg.purity_min_cos)
            st.dropped_enroll_chunks += dropped
        st.fingerprint = l2_normalise(pool.mean(axis=0))[0]
        st.enrolled_at_ms = turn_end_ms
        st.pending = list(pool)
        return True

    def maybe_adapt(self, st: ParticipantState, chunk_embs: np.ndarray, mismatch: float) -> bool:
        """Nudge the centroid toward confidently-same turns.

        Guarded by `adapt_max_mismatch` so a flagged or borderline turn can never
        pull the fingerprint toward an impostor.
        """
        cfg = self.cfg
        if not cfg.adapt_enabled or st.fingerprint is None or not len(chunk_embs):
            return False
        if mismatch > cfg.adapt_max_mismatch:
            return False
        turn_mean = l2_normalise(chunk_embs.mean(axis=0))[0]
        blended = (1 - cfg.adapt_rate) * st.fingerprint + cfg.adapt_rate * turn_mean
        st.fingerprint = l2_normalise(blended)[0]
        return True
