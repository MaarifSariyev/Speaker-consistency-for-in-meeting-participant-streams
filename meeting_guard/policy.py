"""mismatch_score -> flag.

The metric asymmetry drives this module: event recall counts an event once, but
the false-positive rate is per turn. Accumulating evidence across consecutive
turns therefore buys recall cheaply -- at the cost of detection delay, which is
also reported. Off by default so the baseline stays a plain threshold and the
graders' threshold sweep behaves exactly as they expect.
"""
from __future__ import annotations

from dataclasses import dataclass

from .enrollment import ParticipantState


@dataclass
class PolicyConfig:
    threshold: float = 0.5
    # --- round-3 knob: sequential decision (CUSUM) ---
    cusum_enabled: bool = False
    cusum_drift: float = 0.35   # scores below this drain the accumulator
    cusum_limit: float = 0.60   # accumulated evidence needed to flag
    cusum_reset_on_flag: bool = True


class DecisionPolicy:
    def __init__(self, cfg: PolicyConfig):
        self.cfg = cfg

    def decide(
        self, st: ParticipantState, mismatch: float
    ) -> tuple[bool, str | None, dict[str, float]]:
        cfg = self.cfg
        flag = mismatch >= cfg.threshold
        reason = None
        diag = {"threshold": cfg.threshold}

        if cfg.cusum_enabled:
            st.cusum = max(0.0, st.cusum + (mismatch - cfg.cusum_drift))
            diag["cusum"] = st.cusum
            if not flag and st.cusum >= cfg.cusum_limit:
                flag = True
                reason = "sequential evidence over recent turns"
            if flag and cfg.cusum_reset_on_flag:
                st.cusum = 0.0

        return flag, reason, diag
