"""Streaming, strictly causal orchestration.

Contract enforced here:
  * one Result per Turn, emitted before the next Turn is read;
  * a decision uses only the current and earlier turns;
  * participant state resets between meetings;
  * any per-turn failure becomes status="error", never an exception that kills
    the run.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Iterable, Iterator

import numpy as np

from .audio import AudioProvider, ChunkConfig, EnergyVAD, VadConfig, chunk_turn
from .embedder import Embedder
from .enrollment import EnrollConfig, EnrollmentManager
from .overlap import OverlapTracker
from .overlap_audio import AudioOverlapDetector, OverlapAudioConfig
from .policy import DecisionPolicy, PolicyConfig
from .schemas import Result, Status, Turn
from .scoring import Scorer, ScoringConfig


@dataclass
class Config:
    sample_rate: int = 16000
    vad: VadConfig = field(default_factory=VadConfig)
    chunk: ChunkConfig = field(default_factory=ChunkConfig)
    enroll: EnrollConfig = field(default_factory=EnrollConfig)
    scoring: ScoringConfig = field(default_factory=ScoringConfig)
    policy: PolicyConfig = field(default_factory=PolicyConfig)
    overlap_audio: OverlapAudioConfig = field(default_factory=OverlapAudioConfig)
    embedder: str = "dummy"
    embedder_args: dict = field(default_factory=dict)
    strict_chronology: bool = True


class Pipeline:
    def __init__(self, cfg: Config, embedder: Embedder, audio: AudioProvider):
        self.cfg = cfg
        self.embedder = embedder
        self.audio = audio
        self.vad = EnergyVAD(cfg.vad, cfg.sample_rate)
        self.enrollment = EnrollmentManager(cfg.enroll)
        self.overlap = OverlapTracker()
        self.audio_overlap = (
            AudioOverlapDetector(cfg.overlap_audio) if cfg.overlap_audio.enabled else None
        )
        self.scorer = Scorer(cfg.scoring)
        self.policy = DecisionPolicy(cfg.policy)
        self._meeting_id: str | None = None
        self._last_start_ms: int = -1

    # ---------------------------------------------------------------- #
    def _on_new_meeting(self, meeting_id: str) -> None:
        self.enrollment.begin_meeting(meeting_id)
        self.overlap.begin_meeting(meeting_id)
        self._meeting_id = meeting_id
        self._last_start_ms = -1

    def process(self, turn: Turn) -> Result:
        if turn.meeting_id != self._meeting_id:
            self._on_new_meeting(turn.meeting_id)
        if turn.start_time_ms < self._last_start_ms:
            msg = (
                f"{turn.turn_id}: start_time_ms {turn.start_time_ms} precedes "
                f"previous turn {self._last_start_ms} within meeting {turn.meeting_id}"
            )
            if self.cfg.strict_chronology:
                raise ValueError(msg)
        self._last_start_ms = max(self._last_start_ms, turn.start_time_ms)

        st = self.enrollment.state(turn.meeting_id, turn.participant_id)
        if st.first_turn_ms is None:
            st.first_turn_ms = turn.start_time_ms

        # Measured against turns already seen, then registered for later turns.
        overlap = self.overlap.measure(turn)
        self.overlap.add(turn)

        try:
            return self._process_inner(turn, st, overlap)
        except Exception as exc:  # noqa: BLE001 - a bad file must not stop the stream
            return Result.from_turn(
                turn, Status.ERROR, reason=f"{type(exc).__name__}: {exc}"
            )

    def _process_inner(self, turn: Turn, st, overlap: dict[str, float]) -> Result:  # noqa: ANN001
        x = self.audio.load(turn)
        if x.size == 0:
            return Result.from_turn(turn, Status.SKIPPED, reason="empty audio")

        segments = self.vad.segments(x)
        snr_db = self.vad.snr_db(x)
        speech_s = sum(e - s for s, e in segments) / self.cfg.sample_rate
        chunks = chunk_turn(x, segments, self.cfg.chunk, self.cfg.sample_rate)
        debug = {
            "speech_s": round(speech_s, 3),
            "duration_s": round(turn.duration_ms / 1000, 3),
            "n_chunks": len(chunks),
            "vad": self.vad.name,
            "overlap": round(overlap["overlap"], 4),
            "n_concurrent": overlap["n_concurrent"],
            "snr_db": round(snr_db, 2),
        }

        if not chunks or speech_s < self.cfg.enroll.min_turn_speech_s:
            return Result.from_turn(
                turn,
                Status.SKIPPED,
                reason=f"insufficient speech ({speech_s:.2f}s < "
                f"{self.cfg.enroll.min_turn_speech_s:.2f}s)",
                debug=debug,
            )

        chunk_embs = self.embedder.embed(chunks, self.cfg.sample_rate)

        # Measured on the raw turn, not the VAD-concatenated chunks, so the
        # detector sees the audio as recorded.
        audio_overlap = 0.0
        if self.audio_overlap is not None:
            audio_overlap = self.audio_overlap.ratio(x, self.cfg.sample_rate)
            debug["audio_overlap"] = round(audio_overlap, 4)

        # ---- not yet enrolled: this turn feeds the fingerprint ---- #
        if not st.enrolled:
            became = self.enrollment.add_enrollment(
                st, chunk_embs, speech_s, turn.end_time_ms
            )
            debug["pending_speech_s"] = round(st.pending_speech_s, 3)
            debug["enrolled_now"] = became
            return Result.from_turn(
                turn,
                Status.ENROLLING,
                reason=(
                    "fingerprint complete after this turn"
                    if became
                    else f"accumulating fingerprint "
                    f"({st.pending_speech_s:.1f}/{self.cfg.enroll.min_speech_s:.1f}s speech)"
                ),
                debug=debug,
            )

        # ---- enrolled: score ---- #
        quality = {
            "log_speech_s": float(np.log(max(speech_s, 1e-3))),
            "n_chunks": float(len(chunks)),
            "overlap": overlap["overlap"],
            "n_concurrent": overlap["n_concurrent"],
            "audio_overlap": audio_overlap,
            "snr_db": snr_db,
        }
        mismatch, diag = self.scorer.score_turn(chunk_embs, st.fingerprint, quality)
        flag, extra_reason, pol_diag = self.policy.decide(st, mismatch)
        adapted = self.enrollment.maybe_adapt(st, chunk_embs, mismatch)

        st.n_scored += 1
        debug.update(diag)
        debug.update(pol_diag)
        debug["adapted"] = adapted
        return Result.from_turn(
            turn,
            Status.SCORED,
            mismatch_score=mismatch,
            flag=flag,
            reason=extra_reason,
            debug=debug,
        )

    def run(self, turns: Iterable[Turn]) -> Iterator[Result]:
        for turn in turns:
            yield self.process(turn)