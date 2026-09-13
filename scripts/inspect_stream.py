#!/usr/bin/env python3
"""Dump one participant's whole stream: enrollment, owner turns, impostor turns."""
import json, sys, statistics as st

meeting, pid = sys.argv[1], sys.argv[2]
data = "data/dev"
labels = {json.loads(l)["turn_id"]: json.loads(l) for l in open(f"{data}/labels.jsonl") if l.strip()}
turns  = [json.loads(l) for l in open(f"{data}/turns.jsonl") if l.strip()]
res    = {json.loads(l)["turn_id"]: json.loads(l) for l in open("out/dev_b2.jsonl") if l.strip()}
dbg    = {json.loads(l)["turn_id"]: json.loads(l) for l in open("out/dbg_dev_b2.jsonl") if l.strip()}

seq = sorted([t for t in turns if t["meeting_id"] == meeting and t["participant_id"] == pid],
             key=lambda t: t["start_time_ms"])
owner = labels[seq[0]["turn_id"]]["true_speaker"]
print(f"{meeting} / {pid}   owner = {owner}   {len(seq)} turns\n")
groups = {"enroll": [], "owner": [], "impostor": []}
for t in seq:
    tid, r, d = t["turn_id"], res.get(t["turn_id"], {}), dbg.get(t["turn_id"], {})
    spk = labels[tid]["true_speaker"]
    kind = "enroll" if r.get("status") == "enrolling" else ("owner" if spk == owner else "impostor")
    mark = "*" if spk != owner else " "
    print(f" {mark}{kind:9s} {tid:26s} speech {d.get('speech_s','-'):>6}  "
          f"{r.get('status','-'):9s} {r.get('mismatch_score') or '-':>8}  {spk}  {t['audio_path']}")
    if r.get("mismatch_score") is not None:
        groups[kind].append(r["mismatch_score"])
print()
for k, v in groups.items():
    if v:
        print(f"  {k:9s} n={len(v):3d}  median {st.median(v):.3f}  min {min(v):.3f}  max {max(v):.3f}")
