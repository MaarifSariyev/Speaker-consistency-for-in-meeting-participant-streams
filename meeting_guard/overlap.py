"""How much of this turn is another participant already talking over?

Listening to 35 high-scoring same-speaker turns found 24 dominated by another
voice: on a mixed channel, a one-word interjection annotated while somebody else
talks continuously yields a cut in which the labelled speaker is a minority of
the audio. The score is acoustically right and metrically a false positive.

The signal needed to spot that is already in the input. Every turn carries
`start_time_ms` and `duration_ms`, and turns from all participants in a meeting
arrive on one chronological stream, so at decision time the system knows which
other participants were already speaking when this turn began.

This is not the annotated overlap used in the diagnostic scripts. That figure
comes from the reference RTTMs, needs the future, and is not available at
inference. This is a strictly causal approximation:

    only spans that STARTED before the current turn are counted.

It therefore sees a talker who was already going and continues through this
turn -- the dominant crosstalk pattern found by listening -- and misses one who
starts mid-turn. The gap is real and is reported rather than hidden.
"""
from __future__ import annotations

from dataclasses import dataclass, field


@dataclass
class Span:
    start_ms: int
    end_ms: int
    participant_id: str


@dataclass
class OverlapTracker:
    """Per-meeting register of turn spans seen so far."""

    _spans: list[Span] = field(default_factory=list)
    _meeting_id: str | None = None
    # Spans that ended before this cutoff can never overlap a future turn,
    # because turns arrive in start-time order.
    _prune_before_ms: int = 0

    def begin_meeting(self, meeting_id: str) -> None:
        if meeting_id != self._meeting_id:
            self._spans.clear()
            self._meeting_id = meeting_id
            self._prune_before_ms = 0

    def measure(self, turn) -> dict[str, float]:  # noqa: ANN001
        """Overlap features for `turn`, using only earlier-starting turns.

        Call before `add`, so a turn is never counted against itself.
        """
        start, end = turn.start_time_ms, turn.end_time_ms
        span_ms = max(1, end - start)

        pieces: list[tuple[int, int]] = []
        others: set[str] = set()
        for s in self._spans:
            if s.participant_id == turn.participant_id:
                continue
            if s.end_ms <= start or s.start_ms >= end:
                continue
            pieces.append((max(s.start_ms, start), min(s.end_ms, end)))
            others.add(s.participant_id)

        covered = 0
        if pieces:
            pieces.sort()
            cur_s, cur_e = pieces[0]
            for a, b in pieces[1:]:
                if a > cur_e:
                    covered += cur_e - cur_s
                    cur_s, cur_e = a, b
                else:
                    cur_e = max(cur_e, b)
            covered += cur_e - cur_s

        return {
            "overlap": min(1.0, covered / span_ms),
            "n_concurrent": float(len(others)),
        }

    def add(self, turn) -> None:  # noqa: ANN001
        self._spans.append(Span(turn.start_time_ms, turn.end_time_ms, turn.participant_id))
        # Keep the register small on long meetings without changing any result:
        # a span ending before the current turn's start is unreachable from here on.
        if len(self._spans) > 64:
            cutoff = turn.start_time_ms
            self._spans = [s for s in self._spans if s.end_ms > cutoff]