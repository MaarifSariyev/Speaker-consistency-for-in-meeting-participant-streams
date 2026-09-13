#!/usr/bin/env python3
"""Listening tool for the investigation rounds.

    # pick cases at the operating point, then listen in the browser
    python scripts/review.py --turns data/dev/turns.jsonl --labels data/dev/labels.jsonl \
        --results out/dev_b2.jsonl --debug out/dbg_dev_b2.jsonl \
        --threshold 0.34 --round 1 --serve

Selects three kinds of case, because listening only to flags would answer only
half the question:

  fp      scored same-speaker turns ranked by mismatch score (the turns that
          spend the false-positive budget), whether or not they cross the
          threshold
  miss    verified change events with no flagged turn
  control a random sample of ordinary same-speaker turns, so the reviewer sees
          what normal looks like and does not calibrate on outliers alone

Each case is paired with the participant's own enrollment audio -- the turns the
fingerprint was actually built from. A high score is meaningless until you have
heard what it was compared against.

Verdicts are written to a case-log CSV: one row per case, append-only, with the
round number so before/after comparisons stay attributable. With --serve each
verdict is saved as it is entered; without it, the page offers a CSV download.
"""
from __future__ import annotations

import argparse
import csv
import json
import random
import sys
import webbrowser
from collections import defaultdict
from datetime import datetime, timezone
from http.server import SimpleHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from meeting_guard.schemas import read_results, read_turns  # noqa: E402
from scripts.evaluate import build_events, load_labels  # noqa: E402

VERDICTS = [
    ("fp_model", "model error - same voice, score too high"),
    ("crosstalk", "another voice audible in the turn"),
    ("enroll_contaminated", "fingerprint audio contains two people"),
    ("attribution_error", "label/attribution is wrong, flag was right"),
    ("true_change", "genuinely a different speaker"),
    ("low_quality", "too short, clipped, noise or non-speech"),
    ("unclear", "cannot tell from the audio"),
]

FIELDS = [
    "round", "case_type", "turn_id", "meeting_id", "participant_id",
    "start_time_ms", "duration_ms", "status", "mismatch_score", "threshold",
    "source_class", "true_speaker", "owner", "event_id",
    "verdict", "notes", "reviewed_at",
]


def collect_cases(turns, labels, results, threshold, n_fp, n_miss, n_control, seed):
    by_id = {r["turn_id"]: r for r in results}
    turn_by_id = {t.turn_id: t for t in turns}
    events, owners = build_events(turns, labels)
    rng = random.Random(seed)

    def owner_of(t):
        return owners[f"{t.meeting_id}|{t.participant_id}"]

    def flagged(tid):
        row = by_id.get(tid)
        if row is None or row["mismatch_score"] is None:
            return False
        return row["mismatch_score"] >= threshold if threshold is not None else bool(row["flag"])

    # enrollment audio per participant: the turns the fingerprint came from
    enroll: dict[tuple[str, str], list[str]] = defaultdict(list)
    for t in sorted(turns, key=lambda t: (t.meeting_id, t.start_time_ms)):
        row = by_id.get(t.turn_id)
        if row is not None and row["status"] == "enrolling":
            enroll[t.key].append(t.turn_id)

    same_scored = [
        t for t in turns
        if (r := by_id.get(t.turn_id)) and r["status"] == "scored"
        and labels[t.turn_id]["true_speaker"] == owner_of(t)
    ]
    same_scored.sort(key=lambda t: -by_id[t.turn_id]["mismatch_score"])

    cases = []

    def add(t, case_type, event_id=None):
        row = by_id.get(t.turn_id, {})
        cases.append(
            {
                "case_type": case_type,
                "turn_id": t.turn_id,
                "meeting_id": t.meeting_id,
                "participant_id": t.participant_id,
                "start_time_ms": t.start_time_ms,
                "duration_ms": t.duration_ms,
                "audio": t.audio_path,
                "status": row.get("status"),
                "mismatch_score": row.get("mismatch_score"),
                "flagged": flagged(t.turn_id),
                "source_class": labels[t.turn_id].get("source"),
                "true_speaker": labels[t.turn_id]["true_speaker"],
                "owner": owner_of(t),
                "event_id": event_id or labels[t.turn_id].get("event_id"),
                "source_meeting": labels[t.turn_id].get("source_meeting"),
                "source_start_s": labels[t.turn_id].get("source_start_s"),
                "enroll_audio": [
                    turn_by_id[tid].audio_path for tid in enroll[t.key][:3]
                ],
            }
        )

    for t in same_scored[:n_fp]:
        add(t, "fp")

    missed = [ev for ev in events if not any(flagged(tid) for tid in ev["turn_ids"])]
    rng.shuffle(missed)
    for ev in missed[:n_miss]:
        # the first turn of the event is where detection should have happened
        first = min(ev["turn_ids"], key=lambda tid: turn_by_id[tid].start_time_ms)
        add(turn_by_id[first], "miss", ev["event_id"])

    pool = [t for t in same_scored[n_fp:] if t.turn_id not in {c["turn_id"] for c in cases}]
    for t in rng.sample(pool, min(n_control, len(pool))):
        add(t, "control")

    rng.shuffle(cases)
    return cases, {"events": len(events), "missed": len(missed), "same_scored": len(same_scored)}


HTML = """<!doctype html>
<meta charset="utf-8"><title>case review - round __ROUND__</title>
<style>
 body{font:14px/1.5 -apple-system,system-ui,sans-serif;margin:0;background:#f6f6f4;color:#1a1a19}
 header{position:sticky;top:0;background:#fff;border-bottom:1px solid #ddd;padding:10px 16px;display:flex;gap:16px;align-items:center;z-index:9}
 #wrap{max-width:860px;margin:0 auto;padding:16px}
 .card{background:#fff;border:1px solid #ddd;border-radius:8px;padding:14px;margin:0 0 14px}
 .card.done{opacity:.5}
 .row{display:flex;gap:12px;align-items:center;flex-wrap:wrap}
 .tag{font:12px ui-monospace,monospace;background:#eee;padding:2px 6px;border-radius:4px}
 .fp{background:#fde8dd} .miss{background:#dde9fb} .control{background:#e6efe6}
 .score{font:600 18px ui-monospace,monospace}
 audio{height:32px;vertical-align:middle}
 button{font:13px inherit;padding:5px 9px;border:1px solid #bbb;background:#fff;border-radius:5px;cursor:pointer}
 button.sel{background:#1a1a19;color:#fff;border-color:#1a1a19}
 input[type=text]{width:100%;padding:6px;border:1px solid #ccc;border-radius:5px;margin-top:8px}
 .hidden{filter:blur(4px)} .hidden:hover{filter:none}
 .meta{font:12px ui-monospace,monospace;color:#666}
 h3{margin:0 0 8px;font-size:15px}
</style>
<header>
  <b>round __ROUND__</b>
  <span id="prog">0 / __N__</span>
  <span class="meta">threshold __THRESHOLD__</span>
  <button onclick="dl()">download CSV</button>
  <span id="save" class="meta"></span>
</header>
<div id="wrap"></div>
<script>
const CASES = __CASES__;
const ROUND = "__ROUND__", THR = "__THRESHOLD__", SERVE = __SERVE__;
const VERDICTS = __VERDICTS__;
const state = {};

function card(c, i) {
  const enroll = c.enroll_audio.length
    ? c.enroll_audio.map(a => `<audio controls preload="none" src="${a}"></audio>`).join(" ")
    : "<i>no enrolling turns - fingerprint never completed</i>";
  return `<div class="card" id="c${i}">
    <div class="row">
      <span class="tag ${c.case_type}">${c.case_type}</span>
      <span class="score">${c.mismatch_score ?? "-"}</span>
      <span class="tag">${c.status}</span>
      ${c.flagged ? '<span class="tag fp">flagged</span>' : ""}
      <span class="meta">${c.meeting_id} / ${c.participant_id}</span>
    </div>
    <div class="meta">${c.turn_id} · start ${(c.start_time_ms/1000).toFixed(1)}s · ${(c.duration_ms/1000).toFixed(1)}s · ${c.source_class} · source ${c.source_meeting} @ ${c.source_start_s}s</div>
    <h3>turn under test</h3>
    <audio controls preload="none" src="${c.audio}"></audio>
    <h3>fingerprint audio (earlier turns)</h3>
    ${enroll}
    <h3>ground truth <span class="meta">(hover to reveal)</span></h3>
    <div class="meta hidden">true ${c.true_speaker} · owner ${c.owner} · ${c.true_speaker === c.owner ? "SAME speaker" : "DIFFERENT speaker"}${c.event_id ? " · event " + c.event_id : ""}</div>
    <h3>verdict</h3>
    <div class="row" id="v${i}">${VERDICTS.map(([k, label], j) =>
      `<button title="${label}" onclick="pick(${i},'${k}')">${j+1}. ${k}</button>`).join("")}</div>
    <input type="text" id="n${i}" placeholder="what you heard, and why the score came out this way"
      oninput="note(${i})">
  </div>`;
}

document.getElementById("wrap").innerHTML = CASES.map(card).join("");

function pick(i, v) {
  state[i] = Object.assign(state[i] || {}, {verdict: v});
  const box = document.getElementById("v" + i);
  [...box.children].forEach(b => b.classList.toggle("sel", b.textContent.endsWith(v)));
  document.getElementById("c" + i).classList.add("done");
  document.getElementById("prog").textContent =
    Object.values(state).filter(s => s.verdict).length + " / " + CASES.length;
  save(i);
}
function note(i) {
  state[i] = Object.assign(state[i] || {}, {notes: document.getElementById("n" + i).value});
  if (state[i].verdict) save(i);
}
function row(i) {
  const c = CASES[i], s = state[i] || {};
  return {round: ROUND, case_type: c.case_type, turn_id: c.turn_id, meeting_id: c.meeting_id,
    participant_id: c.participant_id, start_time_ms: c.start_time_ms, duration_ms: c.duration_ms,
    status: c.status, mismatch_score: c.mismatch_score, threshold: THR,
    source_class: c.source_class, true_speaker: c.true_speaker, owner: c.owner,
    event_id: c.event_id || "", verdict: s.verdict || "", notes: s.notes || "",
    reviewed_at: new Date().toISOString()};
}
function save(i) {
  if (!SERVE) return;
  fetch("/__verdict", {method: "POST", body: JSON.stringify(row(i))})
    .then(() => document.getElementById("save").textContent = "saved " + CASES[i].turn_id)
    .catch(e => document.getElementById("save").textContent = "save failed: " + e);
}
function dl() {
  const keys = Object.keys(row(0));
  const lines = [keys.join(",")];
  CASES.forEach((_, i) => {
    if (!(state[i] || {}).verdict) return;
    const r = row(i);
    lines.push(keys.map(k => `"${String(r[k]).replace(/"/g, '""')}"`).join(","));
  });
  const a = document.createElement("a");
  a.href = URL.createObjectURL(new Blob([lines.join("\\n")], {type: "text/csv"}));
  a.download = "case_log_round" + ROUND + ".csv";
  a.click();
}
document.addEventListener("keydown", e => {
  if (e.target.tagName === "INPUT") return;
  const cards = [...document.querySelectorAll(".card")];
  const focus = cards.findIndex(c => c.getBoundingClientRect().top > -50);
  if (focus < 0) return;
  if (e.key >= "1" && e.key <= String(VERDICTS.length)) pick(focus, VERDICTS[+e.key - 1][0]);
  if (e.key === " ") { e.preventDefault(); cards[focus].querySelector("audio").play(); }
  if (e.key === "e") { const a = cards[focus].querySelectorAll("audio"); if (a[1]) a[1].play(); }
});
</script>
"""


def serve(root: Path, page: str, log_path: Path, port: int) -> None:
    log_path.parent.mkdir(parents=True, exist_ok=True)
    new_file = not log_path.exists()

    class Handler(SimpleHTTPRequestHandler):
        def __init__(self, *a, **kw):
            super().__init__(*a, directory=str(root), **kw)

        def log_message(self, *a):  # quiet
            pass

        def do_GET(self):
            if self.path in ("/", "/review.html"):
                body = page.encode()
                self.send_response(200)
                self.send_header("Content-Type", "text/html; charset=utf-8")
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)
                return
            super().do_GET()

        def do_POST(self):
            if self.path != "/__verdict":
                self.send_error(404)
                return
            n = int(self.headers.get("Content-Length", 0))
            data = json.loads(self.rfile.read(n))
            with log_path.open("a", newline="", encoding="utf-8") as fh:
                w = csv.DictWriter(fh, fieldnames=FIELDS, extrasaction="ignore")
                if fh.tell() == 0:
                    w.writeheader()
                w.writerow({k: data.get(k, "") for k in FIELDS})
            self.send_response(204)
            self.end_headers()
            print(f"  logged {data.get('turn_id')} -> {data.get('verdict')}")

    if new_file:
        with log_path.open("w", newline="", encoding="utf-8") as fh:
            csv.DictWriter(fh, fieldnames=FIELDS).writeheader()

    url = f"http://127.0.0.1:{port}/review.html"
    print(f"serving {url}\ncase log: {log_path}\nCtrl-C to stop")
    webbrowser.open(url)
    ThreadingHTTPServer(("127.0.0.1", port), Handler).serve_forever()


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--turns", required=True)
    p.add_argument("--labels", required=True)
    p.add_argument("--results", required=True)
    p.add_argument("--debug", default=None, help="debug JSONL from run.py, merged into the cards")
    p.add_argument("--threshold", type=float, default=None,
                   help="operating point for 'flagged'; omit to use the submitted flags")
    p.add_argument("--round", default="1")
    p.add_argument("--n-fp", type=int, default=35)
    p.add_argument("--n-miss", type=int, default=15)
    p.add_argument("--n-control", type=int, default=10)
    p.add_argument("--log", default=None, help="case-log CSV (default reports/case_log.csv)")
    p.add_argument("--serve", action="store_true", help="serve and save verdicts as they are entered")
    p.add_argument("--port", type=int, default=8765)
    p.add_argument("--seed", type=int, default=7)
    args = p.parse_args()

    turns = list(read_turns(args.turns))
    labels = load_labels(Path(args.labels))
    results = read_results(args.results)

    cases, summary = collect_cases(
        turns, labels, results, args.threshold,
        args.n_fp, args.n_miss, args.n_control, args.seed,
    )
    if args.debug:
        dbg = {}
        with open(args.debug, encoding="utf-8") as fh:
            for line in fh:
                if line.strip():
                    o = json.loads(line)
                    dbg[o["turn_id"]] = o
        for c in cases:
            c["debug"] = dbg.get(c["turn_id"], {})

    print(json.dumps(summary, indent=2))
    print(f"{len(cases)} cases: "
          + ", ".join(f"{k}={sum(1 for c in cases if c['case_type'] == k)}"
                      for k in ("fp", "miss", "control")))

    # Plain token substitution rather than str.format: the page is mostly JS
    # and CSS braces, and escaping every one of them is a bug factory.
    page = HTML
    for token, value in (
        ("__ROUND__", str(args.round)),
        ("__N__", str(len(cases))),
        ("__THRESHOLD__", str(args.threshold) if args.threshold is not None else "submitted"),
        ("__CASES__", json.dumps(cases)),
        ("__VERDICTS__", json.dumps(VERDICTS)),
        ("__SERVE__", "true" if args.serve else "false"),
    ):
        page = page.replace(token, value)
    root = Path(args.turns).parent
    log_path = Path(args.log) if args.log else Path("reports") / "case_log.csv"

    if args.serve:
        serve(root, page, log_path, args.port)
    else:
        out = root / "review.html"
        out.write_text(page, encoding="utf-8")
        print(f"wrote {out} -- open it and use the download button for the case log")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())