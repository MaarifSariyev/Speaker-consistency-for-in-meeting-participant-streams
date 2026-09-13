#!/usr/bin/env python3
"""Build participant-attributed turn streams from AMI.

    python scripts/build_dataset.py --split dev  --raw data/raw --out data/dev
    python scripts/build_dataset.py --split test --raw data/raw --out data/eval

Produces `turns.jsonl` (exactly the required input schema), `labels.jsonl`
(ground truth, never an inference input), per-turn WAVs, `sessions.json` and
`stats.json`.

How a session is made
---------------------
A source meeting is cut into fixed-length windows; each window becomes one
session with its own `meeting_id`. Within a window every real speaker becomes a
participant, except that when the session carries a change one speaker is held
back as the impostor and never gets a participant slot of their own.

constructed_within_session
    Participant p1 keeps speaker A's turns before a cut time T and takes speaker
    B's turns after T, both from the SAME window of the SAME meeting. Original
    timestamps are used unchanged, so the stream stays chronological and no
    audio is spliced or re-timed. Same room, same session, same channel: the
    only thing that changes at T is the voice.

constructed_cross_session
    Same construction, but B comes from a different meeting and their turns are
    re-timestamped to follow T. Channel and room differ, so this is the easier
    control. A large gap between the two classes means the system is reading
    channel rather than speaker -- worth reporting either way.

genuine_shared_device
    The far-field channel (Array1-01) treated as a single conference-room
    participant. Everyone in the room really does share one connection, so
    every speaker change is genuine, with acoustics, overlap and turn-taking as
    recorded. Overlapping segments are resolved greedily by start time.

Splits
------
`--split dev` uses AMI's dev list, `--split test` uses AMI's test list. These
come from the Full-corpus-ASR partition, which is speaker-disjoint by design;
`stats.json` reports the speaker set so the claim is checkable rather than
assumed.
"""
from __future__ import annotations

import argparse
import json
import random
import wave
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

CHANNEL_FILE = {"mix": "Mix-Headset", "sdm": "Array1-01"}


# --------------------------------------------------------------------------- #
# references
# --------------------------------------------------------------------------- #
@dataclass(frozen=True)
class Seg:
    start: float
    end: float
    speaker: str

    @property
    def dur(self) -> float:
        return self.end - self.start


def parse_rttm(path: Path) -> list[Seg]:
    segs = []
    for line in path.read_text().splitlines():
        f = line.split()
        if len(f) < 8 or f[0] != "SPEAKER":
            continue
        start, dur = float(f[3]), float(f[4])
        segs.append(Seg(start, start + dur, f[7]))
    return sorted(segs, key=lambda s: (s.start, s.end))


def segs_to_turns(
    segs: list[Seg], merge_gap: float, min_dur: float, max_dur: float
) -> dict[str, list[Seg]]:
    """Merge each speaker's adjacent segments into turns.

    Short turns are kept deliberately: backchannels are where a 1% FPR budget
    actually gets spent, so dropping them would flatter the system.
    """
    by_spk: dict[str, list[Seg]] = {}
    for s in segs:
        cur = by_spk.setdefault(s.speaker, [])
        if cur and s.start - cur[-1].end <= merge_gap:
            cur[-1] = Seg(cur[-1].start, max(cur[-1].end, s.end), s.speaker)
        else:
            cur.append(s)

    out: dict[str, list[Seg]] = {}
    for spk, turns in by_spk.items():
        kept: list[Seg] = []
        for t in turns:
            if t.dur < min_dur:
                continue
            if t.dur <= max_dur:
                kept.append(t)
                continue
            n = int(np.ceil(t.dur / max_dur))
            step = t.dur / n
            kept.extend(Seg(t.start + i * step, t.start + (i + 1) * step, spk) for i in range(n))
        if kept:
            out[spk] = kept
    return out


def resolve_overlaps(turns: list[Seg]) -> list[Seg]:
    """Greedy single-channel stream: accept in start order, skip overlaps."""
    accepted: list[Seg] = []
    for t in sorted(turns, key=lambda s: (s.start, -s.dur)):
        if accepted and t.start < accepted[-1].end:
            continue
        accepted.append(t)
    return accepted


# --------------------------------------------------------------------------- #
# audio
# --------------------------------------------------------------------------- #
def load_meeting(path: Path) -> tuple[np.ndarray, int]:
    try:
        import soundfile as sf  # noqa: PLC0415

        x, sr = sf.read(str(path), dtype="float32", always_2d=True)
        return x.mean(axis=1), int(sr)
    except ImportError:
        with wave.open(str(path), "rb") as wf:
            sr, n_ch = wf.getframerate(), wf.getnchannels()
            raw = wf.readframes(wf.getnframes())
        x = np.frombuffer(raw, dtype="<i2").astype(np.float32) / 32768.0
        if n_ch > 1:
            x = x.reshape(-1, n_ch).mean(axis=1)
        return x, sr


def write_wav(path: Path, x: np.ndarray, sr: int) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with wave.open(str(path), "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(sr)
        wf.writeframes((np.clip(x, -1, 1) * 32767).astype("<i2").tobytes())


def resample_to(x: np.ndarray, sr: int, target: int) -> np.ndarray:
    if sr == target:
        return x
    try:
        import soxr  # noqa: PLC0415

        return soxr.resample(x, sr, target).astype(np.float32)
    except ImportError:
        idx = np.linspace(0, len(x) - 1, int(round(len(x) * target / sr)))
        return np.interp(idx, np.arange(len(x)), x).astype(np.float32)


# --------------------------------------------------------------------------- #
# session assembly
# --------------------------------------------------------------------------- #
@dataclass
class Slot:
    """One turn placed in a participant's stream."""

    participant: str
    speaker: str
    src_start: float          # seconds into the source recording
    src_end: float
    out_start_ms: int         # timestamp in the session timeline
    is_impostor: bool
    event_id: str | None
    source_meeting: str


@dataclass
class Session:
    session_id: str
    source_meeting: str
    channel: str
    source_class: str
    slots: list[Slot] = field(default_factory=list)
    notes: dict = field(default_factory=dict)


def _stream_of(turns: list[Seg], window: tuple[float, float]) -> list[Seg]:
    t0, t1 = window
    return [t for t in turns if t.start >= t0 and t.end <= t1]


def build_constructed(
    meeting: str,
    window: tuple[float, float],
    by_spk: dict[str, list[Seg]],
    session_id: str,
    rng: random.Random,
    with_change: bool,
    impostor_pool: dict[str, list[Seg]] | None,
    impostor_meeting: str | None,
    cut_fraction: tuple[float, float],
    min_owner_speech: float,
    min_impostor_speech: float,
) -> Session | None:
    t0, t1 = window
    streams = {spk: _stream_of(t, window) for spk, t in by_spk.items()}
    streams = {
        spk: t for spk, t in streams.items() if sum(s.dur for s in t) >= min_owner_speech
    }
    if len(streams) < 2:
        return None

    cross = impostor_pool is not None
    sess = Session(
        session_id,
        meeting,
        "mix",
        ("constructed_cross_session" if cross else "constructed_within_session")
        if with_change
        else "same_speaker_only",
    )

    speakers = sorted(streams)
    rng.shuffle(speakers)
    owner_speakers = list(speakers)
    impostor: str | None = None
    impostor_turns: list[Seg] = []

    if with_change:
        cut = t0 + (t1 - t0) * rng.uniform(*cut_fraction)
        if cross:
            pool = {
                spk: t
                for spk, t in impostor_pool.items()
                if sum(s.dur for s in t) >= min_impostor_speech
            }
            if not pool:
                return None
            impostor = rng.choice(sorted(pool))
            impostor_turns = pool[impostor][:12]
        else:
            # hold one speaker back: they never get a participant slot, so their
            # voice appears only as the impostor
            candidates = [
                s
                for s in speakers
                if sum(x.dur for x in streams[s] if x.start >= cut) >= min_impostor_speech
            ]
            if not candidates:
                return None
            impostor = rng.choice(candidates)
            owner_speakers.remove(impostor)
            impostor_turns = [s for s in streams[impostor] if s.start >= cut]
        if not owner_speakers:
            return None
        owner = owner_speakers[0]
        if sum(s.dur for s in streams[owner] if s.end <= cut) < min_owner_speech:
            return None
        sess.notes = {
            "cut_s": round(cut - t0, 2),
            "owner": owner,
            "impostor": impostor,
            "impostor_meeting": impostor_meeting or meeting,
        }
    else:
        cut = t1

    event_id = f"{session_id}|p1|{impostor}" if with_change else None

    for i, spk in enumerate(owner_speakers, start=1):
        pid = f"p{i}"
        turns = streams[spk]
        if pid == "p1" and with_change:
            turns = [t for t in turns if t.end <= cut]
        for t in turns:
            sess.slots.append(
                Slot(pid, spk, t.start, t.end, int((t.start - t0) * 1000), False, None, meeting)
            )

    if with_change and impostor_turns:
        if cross:
            # re-timestamp the foreign turns to follow the cut, keeping their gaps
            base = cut - impostor_turns[0].start
            for t in impostor_turns:
                sess.slots.append(
                    Slot(
                        "p1",
                        impostor,
                        t.start,
                        t.end,
                        int((t.start + base - t0) * 1000),
                        True,
                        event_id,
                        impostor_meeting or meeting,
                    )
                )
        else:
            for t in impostor_turns:
                sess.slots.append(
                    Slot("p1", impostor, t.start, t.end, int((t.start - t0) * 1000), True, event_id, meeting)
                )

    sess.slots.sort(key=lambda s: (s.out_start_ms, s.participant))
    return sess if sess.slots else None


def build_room(
    meeting: str,
    window: tuple[float, float],
    by_spk: dict[str, list[Seg]],
    session_id: str,
) -> Session | None:
    t0, t1 = window
    all_turns = [t for turns in by_spk.values() for t in _stream_of(turns, window)]
    stream = resolve_overlaps(all_turns)
    if len(stream) < 6:
        return None

    owner = stream[0].speaker
    sess = Session(session_id, meeting, "sdm", "genuine_shared_device")
    sess.notes = {"room_owner": owner, "n_speakers": len({t.speaker for t in stream})}

    ev_idx, prev_speaker, event_id = 0, None, None
    for t in stream:
        is_imp = t.speaker != owner
        # A new event starts when a non-owner begins speaking, and also when one
        # non-owner hands over to a different non-owner: two people are two
        # events, which is how the evaluator derives them from labels.
        if is_imp and t.speaker != prev_speaker:
            ev_idx += 1
            event_id = f"{session_id}|room|{ev_idx}"
        if not is_imp:
            event_id = None
        prev_speaker = t.speaker
        sess.slots.append(
            Slot("room", t.speaker, t.start, t.end, int((t.start - t0) * 1000), is_imp, event_id, meeting)
        )
    return sess


# --------------------------------------------------------------------------- #
# emit
# --------------------------------------------------------------------------- #
def emit(
    sess: Session,
    audio_cache: dict[tuple[str, str], tuple[np.ndarray, int]],
    out_dir: Path,
    out_sr: int,
) -> tuple[list[dict], list[dict]]:
    turns_rows, label_rows = [], []
    for i, slot in enumerate(sess.slots, start=1):
        key = (slot.source_meeting, sess.channel)
        if key not in audio_cache:
            continue
        x, sr = audio_cache[key]
        a, b = int(slot.src_start * sr), int(slot.src_end * sr)
        clip = x[a:b]
        if clip.size < int(0.1 * sr):
            continue
        clip = resample_to(clip, sr, out_sr)
        turn_id = f"{sess.session_id}_t{i:04d}"
        rel = f"audio/{sess.session_id}/{turn_id}.wav"
        write_wav(out_dir / rel, clip, out_sr)
        turns_rows.append(
            {
                "meeting_id": sess.session_id,
                "participant_id": slot.participant,
                "turn_id": turn_id,
                "start_time_ms": slot.out_start_ms,
                "duration_ms": int(round(len(clip) / out_sr * 1000)),
                "audio_path": rel,
            }
        )
        label_rows.append(
            {
                "turn_id": turn_id,
                "true_speaker": slot.speaker,
                "source": sess.source_class,
                "event_id": slot.event_id,
                "source_meeting": slot.source_meeting,
                "source_start_s": round(slot.src_start, 3),
                "sample_rate": out_sr,
            }
        )
    return turns_rows, label_rows


def summarise(turns, labels, sessions, split) -> dict:
    hours = sum(t["duration_ms"] for t in turns) / 3.6e6
    events: dict[str, str] = {l["event_id"]: l["source"] for l in labels if l["event_id"]}
    by_class: dict[str, int] = {}
    for src in events.values():
        by_class[src] = by_class.get(src, 0) + 1
    return {
        "split": split,
        "source_meetings": sorted({s["source_meeting"] for s in sessions}),
        "sessions": len(sessions),
        "turns": len(turns),
        "audio_hours": round(hours, 2),
        "speakers": sorted({l["true_speaker"] for l in labels}),
        "n_speakers": len({l["true_speaker"] for l in labels}),
        "participants": len({(t["meeting_id"], t["participant_id"]) for t in turns}),
        "participants_with_change": len({e.split("|")[0] + "|" + e.split("|")[1] for e in events}),
        "events_total": len(events),
        "events_by_class": by_class,
        # Sessions carry a class, but most of their turns are the owner speaking.
        # Counting those as "change" turns would badly overstate the data, so
        # impostor turns (event_id set) and same-speaker turns are reported apart.
        "impostor_turns_by_class": {
            c: sum(1 for l in labels if l["source"] == c and l["event_id"])
            for c in sorted({l["source"] for l in labels})
        },
        "same_speaker_turns_by_class": {
            c: sum(1 for l in labels if l["source"] == c and not l["event_id"])
            for c in sorted({l["source"] for l in labels})
        },
        "same_speaker_turns_total": sum(1 for l in labels if not l["event_id"]),
        "impostor_turns_total": sum(1 for l in labels if l["event_id"]),
        "sample_rates": sorted({l["sample_rate"] for l in labels}),
        "median_turn_s": round(float(np.median([t["duration_ms"] for t in turns])) / 1000, 2),
        "turns_under_1s": sum(1 for t in turns if t["duration_ms"] < 1000),
    }


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--split", choices=["train", "dev", "test"], required=True)
    p.add_argument("--raw", default="data/raw", help="root written by fetch_ami.py")
    p.add_argument("--out", required=True)
    p.add_argument("--window-min", type=float, default=8.0, help="session length in minutes")
    p.add_argument("--max-windows", type=int, default=3, help="windows taken per meeting")
    p.add_argument("--change-rate", type=float, default=0.35, help="fraction of close-talk sessions with a change")
    p.add_argument("--cross-share", type=float, default=0.3, help="of those, fraction using a foreign impostor")
    p.add_argument("--room-sessions", type=int, default=8, help="far-field conference-room sessions")
    p.add_argument("--merge-gap", type=float, default=0.4)
    p.add_argument("--min-turn-s", type=float, default=0.4)
    p.add_argument("--max-turn-s", type=float, default=25.0)
    p.add_argument("--min-owner-speech", type=float, default=15.0)
    p.add_argument("--min-impostor-speech", type=float, default=8.0)
    p.add_argument("--out-sr", type=int, default=16000)
    p.add_argument(
        "--sr48-share",
        type=float,
        default=0.15,
        help="fraction of sessions written at 48 kHz, to exercise both input rates",
    )
    p.add_argument("--seed", type=int, default=13)
    args = p.parse_args()

    rng = random.Random(args.seed)
    raw, out = Path(args.raw), Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    refs = raw / "refs" / args.split

    rttms = sorted(refs.glob("*.rttm"))
    if not rttms:
        raise SystemExit(f"no RTTM files in {refs} -- run: python scripts/fetch_ami.py --split {args.split}")

    meetings = {
        path.stem: segs_to_turns(parse_rttm(path), args.merge_gap, args.min_turn_s, args.max_turn_s)
        for path in rttms
    }

    cache: dict[tuple[str, str], tuple[np.ndarray, int]] = {}

    def need(uri: str, channel: str) -> bool:
        key = (uri, channel)
        if key in cache:
            return True
        path = raw / "amicorpus" / uri / "audio" / f"{uri}.{CHANNEL_FILE[channel]}.wav"
        if not path.exists():
            return False
        cache[key] = load_meeting(path)
        return True

    all_turns, all_labels, session_meta = [], [], []
    win_s = args.window_min * 60

    # ---- close-talk sessions ---- #
    for uri, by_spk in meetings.items():
        if not need(uri, "mix"):
            print(f"skip {uri}: no Mix-Headset audio")
            continue
        x, sr = cache[(uri, "mix")]
        dur = len(x) / sr
        n_win = min(args.max_windows, max(1, int(dur // win_s)))
        for w in range(n_win):
            window = (w * win_s, min((w + 1) * win_s, dur))
            with_change = rng.random() < args.change_rate
            cross = with_change and rng.random() < args.cross_share
            pool, pool_meeting = None, None
            if cross:
                # A "cross-session" impostor from the same AMI series is the same
                # person in the same room, so their voice already bleeds into the
                # host meeting's mixed channel. That is not a channel-mismatch
                # control -- exclude the whole series, not just the meeting.
                series = uri[:-1] if uri[-1].isalpha() else uri
                others = [m for m in meetings if not m.startswith(series)]
                pool_meeting = rng.choice(others) if others else None
                if pool_meeting and need(pool_meeting, "mix"):
                    pool = meetings[pool_meeting]
                else:
                    pool_meeting = None
            sess = build_constructed(
                uri, window, by_spk, f"{uri}_w{w}", rng, with_change,
                pool, pool_meeting, (0.5, 0.7),
                args.min_owner_speech, args.min_impostor_speech,
            )
            if sess is None:
                continue
            out_sr = 48000 if rng.random() < args.sr48_share else args.out_sr
            t_rows, l_rows = emit(sess, cache, out, out_sr)
            if not t_rows:
                continue
            all_turns += t_rows
            all_labels += l_rows
            session_meta.append(
                {
                    "session_id": sess.session_id,
                    "source_meeting": uri,
                    "channel": "mix",
                    "class": sess.source_class,
                    "window_s": [round(window[0], 1), round(window[1], 1)],
                    "sample_rate": out_sr,
                    "n_turns": len(t_rows),
                    **sess.notes,
                }
            )

    # ---- far-field conference-room sessions ---- #
    room_done = 0
    for uri, by_spk in meetings.items():
        if room_done >= args.room_sessions:
            break
        if not need(uri, "sdm"):
            continue
        x, sr = cache[(uri, "sdm")]
        window = (0.0, min(win_s, len(x) / sr))
        sess = build_room(uri, window, by_spk, f"{uri}_room")
        if sess is not None:
            t_rows, l_rows = emit(sess, cache, out, args.out_sr)
            if t_rows:
                all_turns += t_rows
                all_labels += l_rows
                session_meta.append(
                    {
                        "session_id": sess.session_id,
                        "source_meeting": uri,
                        "channel": "sdm",
                        "class": sess.source_class,
                        "window_s": [0.0, round(window[1], 1)],
                        "sample_rate": args.out_sr,
                        "n_turns": len(t_rows),
                        **sess.notes,
                    }
                )
                room_done += 1
        cache.pop((uri, "sdm"), None)

    if not all_turns:
        raise SystemExit("no sessions built -- check that audio files were downloaded")

    (out / "turns.jsonl").write_text("\n".join(json.dumps(r) for r in all_turns) + "\n", encoding="utf-8")
    (out / "labels.jsonl").write_text("\n".join(json.dumps(r) for r in all_labels) + "\n", encoding="utf-8")
    (out / "sessions.json").write_text(json.dumps(session_meta, indent=2), encoding="utf-8")

    stats = summarise(all_turns, all_labels, session_meta, args.split)
    (out / "stats.json").write_text(json.dumps(stats, indent=2), encoding="utf-8")
    printable = {k: v for k, v in stats.items() if k not in {"speakers", "source_meetings"}}
    printable["n_source_meetings"] = len(stats["source_meetings"])
    print(json.dumps(printable, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())