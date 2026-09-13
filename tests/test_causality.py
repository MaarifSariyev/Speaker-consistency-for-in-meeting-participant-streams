"""The tests that protect against the single most disqualifying bug.

The task states: "A decision may use only the current and earlier turns; later
audio must not change earlier outputs." That is easy to violate accidentally
(fitting anything on the whole file, normalising scores globally, revising a
fingerprint retroactively) and invisible in aggregate metrics. So it gets an
automated test rather than a code review.

Run with:  python -m pytest tests -q   (or: python tests/test_causality.py)
"""
from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from meeting_guard import Config, Pipeline, build_embedder  # noqa: E402
from meeting_guard.schemas import Status  # noqa: E402
from tests.synthetic import SyntheticAudioProvider, default_scenario, make_meeting  # noqa: E402


def build(cfg: Config | None = None):
    turns, speaker_of, duration_of = default_scenario()
    cfg = cfg or Config(embedder="dummy")
    audio = SyntheticAudioProvider(speaker_of, duration_of)
    return turns, Pipeline(cfg, build_embedder("dummy"), audio)


def _rows(results):
    return [r.to_dict() for r in results]


def test_prefix_invariance():
    """Running on the first k turns must reproduce the first k rows exactly."""
    turns, pipe = build()
    full = _rows(pipe.run(turns))

    for k in range(1, len(turns) + 1):
        _, pipe_k = build()
        prefix = _rows(pipe_k.run(turns[:k]))
        assert prefix == full[:k], (
            f"prefix of length {k} diverged from the full run at turn "
            f"{turns[len(prefix) - 1].turn_id if prefix else '<none>'}"
        )


def test_appending_turns_does_not_rewrite_history():
    """Feeding turns one at a time to a single pipeline gives the same rows."""
    turns, pipe = build()
    incremental = [pipe.process(t).to_dict() for t in turns]
    _, pipe2 = build()
    batched = _rows(pipe2.run(turns))
    assert incremental == batched


def test_meeting_state_is_reset():
    """A participant id reused in a second meeting starts from scratch."""
    plan = {"p1": [("A", 6.0), ("A", 6.0), ("A", 5.0)]}
    t1, s1, d1 = make_meeting("m_one", plan)
    t2, s2, d2 = make_meeting("m_two", plan, start_ms=0)

    cfg = Config(embedder="dummy")
    audio = SyntheticAudioProvider({**s1, **s2}, {**d1, **d2})
    pipe = Pipeline(cfg, build_embedder("dummy"), audio)
    rows = _rows(pipe.run(t1 + t2))

    m1 = [r for r in rows if r["meeting_id"] == "m_one"]
    m2 = [r for r in rows if r["meeting_id"] == "m_two"]
    assert [r["status"] for r in m1] == [r["status"] for r in m2], (
        "second meeting did not re-enroll from scratch -- state leaked across meetings"
    )


def test_output_contract():
    turns, pipe = build()
    rows = _rows(pipe.run(turns))
    assert len(rows) == len(turns), "exactly one row per input turn"
    for row, turn in zip(rows, turns, strict=True):
        assert row["turn_id"] == turn.turn_id
        assert row["participant_id"] == turn.participant_id
        assert row["meeting_id"] == turn.meeting_id
        assert row["status"] in {s.value for s in Status}
        assert set(row) == {
            "meeting_id",
            "participant_id",
            "turn_id",
            "status",
            "mismatch_score",
            "flag",
            "reason",
        }
        if row["status"] == "scored":
            assert 0.0 <= row["mismatch_score"] <= 1.0
        else:
            assert row["mismatch_score"] is None
            assert row["flag"] is False, "flag must be false when unscored"
        if row["status"] in {"skipped", "error", "enrolling"}:
            assert row["reason"], "non-scored states must explain themselves"


def test_threshold_monotonicity():
    """Lowering the threshold can only add flags, never remove them."""
    turns, _ = build()
    flags_by_thr = {}
    for thr in (0.2, 0.4, 0.6, 0.8):
        cfg = Config(embedder="dummy")
        cfg.policy.threshold = thr
        _, pipe = build(cfg)
        flags_by_thr[thr] = {
            r["turn_id"] for r in _rows(pipe.run(turns)) if r["flag"]
        }
    thrs = sorted(flags_by_thr)
    for lo, hi in zip(thrs, thrs[1:], strict=False):
        assert flags_by_thr[hi] <= flags_by_thr[lo], (
            f"flags at threshold {hi} are not a subset of those at {lo}"
        )


def test_short_turns_are_skipped_not_scored():
    turns, pipe = build()
    rows = _rows(pipe.run(turns))
    short = [r for r, t in zip(rows, turns, strict=True) if t.duration_ms < 500]
    assert short, "scenario should contain at least one very short turn"
    assert all(r["status"] == "skipped" for r in short)


if __name__ == "__main__":
    failures = 0
    for name, fn in sorted(globals().items()):
        if not name.startswith("test_") or not callable(fn):
            continue
        try:
            fn()
        except AssertionError as exc:
            failures += 1
            print(f"FAIL {name}: {exc}")
        except Exception as exc:  # noqa: BLE001
            failures += 1
            print(f"ERROR {name}: {type(exc).__name__}: {exc}")
        else:
            print(f"ok   {name}")
    print(f"\n{'FAILED' if failures else 'all tests passed'} ({failures} failure(s))")
    raise SystemExit(1 if failures else 0)
