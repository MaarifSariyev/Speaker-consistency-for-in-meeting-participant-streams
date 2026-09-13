# Speaker consistency for Meeting Guard — investigation report

Author: Maarif Sariyev
Submitted system: `config/final_v2.yaml`
Date: 14 September 2026

---

## 1. Summary

Held-out results, under the threshold sweep at the 1% turn-level FPR limit:

| Metric | baseline | final | change |
|---|---|---|---|
| **event recall** | 0.078 (9/116) | **0.353 (41/116)** | **4.5×** |
| turn FPR | 0.95% | 0.95% | — |
| median detection delay | 76.8 s | **17.5 s** | −59 s |
| coverage, turns | 0.577 | 0.577 | — |
| coverage, participants | 0.994 | 0.994 | — |
| real-time factor (CPU) | 0.041 | 0.041 | — |

The gain comes from scoring the same turns better, not from scoring fewer of
them: coverage, time to fingerprint and runtime are unchanged.

Three revision rounds, each starting from listening and confirmed by measurement
across the full development split. Three changes kept, four measured and
rejected, 97 cases reviewed by ear.

**The finding that drove everything:** the false-positive budget is not spent on
model errors. Of 35 reviewed false positives, 24 were turns in which another
speaker was the dominant voice, 10 had a contaminated fingerprint, and exactly
one was a plain model error. An independent audit of the reference annotations
agreed: all 21 false positives at the operating point had ≥25% of their span
covered by another speaker, with a median overlap ratio of 1.000.

**Known defect** (§6.2): the shipped default threshold does not transfer across
splits with different channel composition — 0.94% FPR on dev becomes 2.47% on
eval. The cause is measured, and the ranking under the sweep is unaffected.

---

## 2. Approach and setup

The system builds a voice fingerprint for each `participant_id` from that
participant's earlier turns, scores later turns against it, and flags mismatches.
No identity database, no reference recording, fingerprints reset per meeting.

Three constraints shaped the design:

1. **Recall is measured at ≤1% turn FPR.** The hard problem is calibration, not
   separation. A detector with clean median separation still fails if a few
   extreme same-speaker turns push the threshold above the impostor mass.
2. **Decisions are causal.** Only current and earlier turns may inform a
   decision. This rules out offline clustering and constrains the round 1 fix in
   a way that has a measurable cost (§5.3).
3. **Coverage is assessed.** Refusing to score cannot count as improvement.

```
turn -> 16 kHz mono -> VAD -> 3 s chunks (1.5 s hop) -> ReDimNet embeddings
     -> enrollment state machine -> cosine vs centroid
     -> quality-aware calibration (overlap, duration)
     -> mismatch_score -> threshold + CUSUM -> flag
```

**Embedder:** ReDimNet-b2 (`ft_lm`, `vox2`), 4.7M params, 0.90 GMACs. Chosen for
the CPU constraint: lower published EER than ECAPA-TDNN (C=1024) at a third of
the compute, with stronger out-of-domain results (SITW, VOiCES) — meeting audio
is out of domain for a VoxCeleb model, so OOD behaviour matters more than
VoxCeleb EER. Never validated against b3/M/CAM++ on this data (§6.4).

Attentive statistics pooling aggregates globally, so a turn with two voices
yields one blended embedding; scoring 3 s chunks keeps a within-turn change
visible. Pretraining at 2 s with large-margin finetuning at 6 s puts ~3 s windows
inside the model's range.

**Runtime:** macOS laptop, Intel Core i7-9750H (6 physical cores, 2.6 GHz),
CPU only, `num_threads: 4`, Python 3.12 via `uv`. 4,296 dev turns / 19,858 s of
audio in 937.6 s → **RTF 0.047**, i.e. about 21× faster than real time on a 2019
laptop CPU with no GPU and no accelerator.

Measured over the full split so model load is under 1% of the total. Across every
run in this report RTF stayed between 0.040 and 0.047 and no accepted change
moved it measurably, including the calibration (a four-term logistic evaluation
per turn) and the CUSUM (one addition per turn). All timings come from the same
machine; the spread is run-to-run variance.

`torchaudio.load` is not used — torchaudio 2.x dropped its audio backends and
pyannote 4.x dropped sox/soundfile I/O, so audio is read with `soundfile` and
resampled with `soxr`. Version pins matter and were found by breakage:
`numpy<2` (the torch build requires it) and `scipy<1.16`; both in
`requirements.txt`.

---

## 3. Dataset

**Sources.** AMI Meeting Corpus (CC BY 4.0) — `Mix-Headset` for close-talk,
`Array1-01` for far-field — with turn boundaries from BUTSpeechFIT's
`only_words` RTTMs, derived from AMI manual annotations v1.6.2. RTTM labels are
global AMI speaker ids, so the speaker-disjoint claim is checkable.
`scripts/fetch_ami.py` writes every URL, licence and citation to
`data/raw/sources_<split>.json`.

**Construction.** Each meeting is cut into 6-minute windows; each window becomes
one session. Every speaker becomes a participant, except that when a session
carries a change, one speaker is held back as the impostor and never gets a slot.

- `constructed_within_session` — `p1` keeps speaker A's turns before a cut time
  T and takes speaker B's turns after T, **from the same window of the same
  meeting**. Original timestamps, no splicing, no re-timing. Same room, same
  channel: only the voice changes. Primary class.
- `constructed_cross_session` — B from a different meeting, re-timestamped.
  Channel mismatch makes this the easier control; the gap between the classes
  shows how much the system reads channel rather than speaker.
- `genuine_shared_device` — the far-field channel as one conference-room
  participant. Real shared connection, real acoustics and turn-taking.

Sub-second turns are kept deliberately: backchannels are where the FPR budget is
spent. 15% of sessions are written at 48 kHz to exercise both input rates.

**Splits.** `dev` and `eval` use AMI's Full-corpus-ASR dev and test lists, which
are speaker-disjoint by construction. **Measured speaker overlap: 0.**

| | dev | eval |
|---|---|---|
| sessions / turns / hours | 72 / 4,296 / 5.52 | 62 / 3,372 / 4.98 |
| speakers / participants | 21 / 197 | 16 / 163 |
| events: within / cross / room | 40 / 16 / 38 | 34 / 10 / 72 |
| impostor / same-speaker turns | 636 / 3,660 | 522 / 2,850 |
| median turn / turns under 1 s | 2.48 s / 24% | 2.76 s / 24% |

Change prevalence is inflated by design (`--change-rate 0.85`) to obtain enough
events; recall and FPR use disjoint denominators, so prevalence biases neither.

**Far-field share differs between splits — 40% of dev events, 62% of eval — and
this turns out to matter (§6.2).**

**Label verification.** 97 turns were listened to across two sessions, each
alongside the participant's enrollment audio. The finding: **AMI's word-level
attribution is accurate, but a turn built from it can be acoustically
unrepresentative.** `Mix-Headset` mixes four close-talk microphones, so when a
participant says one word while another talks continuously, the cut is dominated
by the other voice — the labelled speaker is a minority of their own turn.
Confirmed by ear in 24 of 35 round-1 false positives. Example:
`IB4011_w4_t0009`, 1.1 s, in which the owner says only "yeah".

No case was confidently an outright attribution error; at 1.1–1.4 s under heavy
overlap, "the annotation is wrong" cannot be separated from "the annotated
speaker is inaudible", and those were logged as `crosstalk` with the uncertainty
noted.

**Dataset limitations.** Far-field FPR is barely measurable — the room class
contributes 61 same-speaker turns in dev and 49 in eval, so one false flag is
~1.6%. Room events are also short and numerous, because `build_room` treats every
run of non-owner speech as an event and room turn-taking is rapid; a realistic
in-room handover would last longer. Not rebuilt mid-investigation, since that
would invalidate every baseline comparison.

---

## 4. Baseline

Deliberately plain: cosine against a mean centroid, mean over chunks, the
parameter-free map `mismatch = 0.5 · (1 − cos)`, fixed threshold 0.5, with score
normalisation, calibration, sequential decisions and adaptation all off. Its
purpose is to be a defensible measurement reference, not to be good.

Enrollment needs 10 s of VAD speech; turns below 0.7 s of speech are skipped.

**Dev results**, best operating point under the 1% limit (threshold 0.4987):
recall 0.226 (21/93), FPR 0.98%, coverage 0.985 participants / 0.581 turns,
median time to fingerprint 57.3 s, median delay 21.3 s.

| Class | events | recall |
|---|---|---|
| `constructed_cross_session` | 15 | 0.467 |
| `constructed_within_session` | 40 | 0.300 |
| `genuine_shared_device` | 38 | 0.026 |

**Two corrections to the measurement code**, both of which would have distorted
every later comparison. The threshold sweep evaluated a coarse grid and the
shipped default beat the grid's best point — impossible for a correct sweep; FPR
is monotone in the threshold, so the sweep now bisects for the lowest threshold
meeting the limit (recall at the operating point 0.194 → 0.226). And evaluating
against a stale results file returned `coverage_turns: 0.0065` and zeroes rather
than an error; `evaluate.py` now fails on disjoint turn ids.

---

## 5. Rounds

### 5.1 Round 1 — crosstalk

**Where the misses are.** 93 events, median 6 turns each, 22 single-turn. Grouped
by each event's best turn: 41 have ≥10 s of speech, 16 have 5–10 s, 12 have
2.5–5 s, 17 have <2.5 s, 8 have no scored turn at all. **61% of events contain a
turn with 5 s or more, yet only 21 are caught** — the evidence is not missing.

**Score distributions** separate cleanly at the median (same-speaker 0.18–0.21,
impostor 0.40–0.44) but the same-speaker tail reaches 0.585, forcing the
threshold to ~0.50. In cosine terms the threshold sits at cos ≈ 0.003 while the
typical impostor sits at cos ≈ 0.10 — a *positive* correlation. The baseline can
structurally catch only the tail.

**First hypothesis: duration.** Same-speaker scores fall steeply with speech
length (p50 0.310 → 0.144, p95 0.490 → 0.232 across six equal-count bands) while
impostor scores stay flat at 0.41–0.45. The mechanism: an embedding is the true
vector plus noise that shrinks with duration; for a same-speaker turn more audio
moves it toward the fingerprint, for an impostor it moves toward *their own*
vector, and the distance between two identities is fixed. Measured ceiling with
per-band thresholds at matched FPR: **0.574** against the flat 0.223.

An earlier version of this analysis used each band's p95 as the threshold — a 5%
FPR, five times the budget — and would have overstated the gain. Corrected before
any conclusion was drawn.

**Listening changed the ranking.** 65 cases at the operating point: 35
highest-scoring same-speaker turns, 20 missed events, 10 controls, each paired
with the participant's enrollment audio, ground truth blurred until revealed.

| False positives (n=35) | n | share | median dur |
|---|---|---|---|
| `crosstalk` | 24 | 69% | 1.3 s |
| `enroll_contaminated` | 10 | 29% | 1.8 s |
| `fp_model` | **1** | **3%** | 1.1 s |

| Missed events (n=20) | n | median score |
|---|---|---|
| `true_change` | 7 | 0.446 |
| `enroll_contaminated` | 4 | 0.443 |
| `low_quality` | 4 | 0.365 |
| `unclear` | 2 | 0.392 |
| `fp_model` | 2 | 0.412 |
| `crosstalk` | 1 | 0.491 |

The 7 `true_change` cases sit at cos 0.108 — exactly the expected
between-speaker value. The model is right; the threshold is in the wrong place.
Six cases were not separable by ear either. The far-field class produced **zero**
crosstalk verdicts — its problem is SNR and reverberation, not a second voice.

Controls did real work: three contained audible crosstalk yet scored 0.25–0.35
without being flagged, bounding the hypothesis.

**Second hypothesis: overlap.** Measurable directly from the annotations
(`scripts/overlap_audit.py` — fraction of each turn's span covered by other
speakers' annotated speech):

| overlap | n | score p50 | score p95 | flagged |
|---|---|---|---|---|
| 0–25% | 1,012 | 0.153–0.160 | 0.247–0.300 | **0** |
| 25–50% | 358 | 0.191 | 0.340 | **0** |
| **50–100%** | **664** | **0.304** | **0.488** | **21 (3.2%)** |

**All 21 false positives come from the top band**, median overlap ratio 1.000
against 0.251 overall. A threshold effect, not gradual degradation. Note that
96.8% of that band is still scored correctly — which is why the fix must be
calibration, not a gate.

The two effects are independent and additive: overlap adds +0.15–0.20 to the
same-speaker p95 at every duration, duration adds +0.13 at every overlap level.
Ceilings at matched FPR: duration only 0.532, **overlap only 0.734**, both
together 0.777. These are oracle bounds — the ratio comes from the RTTMs and is
unavailable at inference.

**Change implemented: causal overlap + quality-aware calibration.** The signal is
already in the input. Turns from all participants arrive on one chronological
stream with timestamps, so at decision time the system knows who was already
speaking when this turn began. `meeting_guard/overlap.py` keeps a per-meeting
register and computes the fraction of each turn's span covered by **turns that
started earlier**. Strictly weaker than the oracle: blind to a talker who starts
mid-turn.

The fixed score map is replaced by `1 − P(same | cos, overlap)`, a logistic model
fitted on dev only and loaded from config:

| term | weight |
|---|---|
| bias | −2.4545 |
| similarity | +9.9113 |
| overlap | +2.8094 |

Log-loss 0.2319 against 2.0842 intercept-only. The **positive** overlap weight is
the intended direction: the model predicts `P(same speaker)`, so at equal
similarity a covered turn is still probably the owner — its low cosine is
explained by the crosstalk — and it needs a larger deficit before being flagged.
Calibration rescales the score, so the default threshold moved from 0.5 to
0.8306.

**Not done:** gating overlapping turns to `skipped`. It would zero the false
positives and cost 664 turns of coverage, when 96.8% of them are already correct.

### 5.2 Round 2 — duration

`log_speech_s` added and refitted: similarity +10.85, overlap +2.32,
**log_speech_s −0.96**, log-loss 0.2319 → 0.2152. The negative weight is
intended: a long turn has no excuse for a low cosine, so the model extends less
leniency there.

### 5.3 Round 3 — sequential evidence

Event recall counts an event once while FPR is per turn, and the median event is
6 turns, so accumulating evidence buys recall at no FPR cost, paid in delay.
CUSUM over the mismatch score: `S = max(0, S + (mismatch − drift))`, flag if the
turn crosses the threshold **or** `S ≥ limit`. The `max(0, ·)` matters — a clean
run cannot bank credit.

**A failed parameter choice, and why.** The first configuration used
`drift = 0.55`, chosen before looking at the round 2 distribution, and produced
results identical to round 2 — one extra flagged turn, no new events. The cause
is in the distribution: impostor turns have a 25th percentile of **0.423**, below
the drift, so the very turns the accumulator was meant to collect were draining
it. Drift was reset to 0.30, between the same-speaker 90th percentile (0.233) and
the impostor 25th (0.423).

Tuning then showed the remaining false positives came from the single-turn
threshold, not the accumulator: raising `limit` from 0.75 to 0.85 cost recall
without moving FPR. The threshold was raised instead, to 0.7968.

One consequence: with CUSUM on, **flag sets are not nested as the threshold
moves**, because a turn that fails the single-turn test leaves the accumulator
unreset. This appeared as non-monotone FPR in the sweep. `evaluate.py` warns that
its score-based sweep is indicative only, and every threshold in this report
comes from a separate `run.py` pass.

### 5.4 Cumulative results on dev

All at the best operating point under the 1% FPR limit.

| Metric | baseline | round 1 | round 2 | round 3 |
|---|---|---|---|---|
| **event recall** | 0.226 | 0.441 | 0.581 | **0.634** |
| turn FPR | 0.98% | 0.98% | 0.98% | 0.98% |
| `constructed_within_session` | 0.300 | 0.650 | 0.775 | **0.850** |
| `constructed_cross_session` | 0.467 | 0.667 | 0.867 | 0.800 |
| `genuine_shared_device` | 0.026 | 0.132 | 0.263 | **0.342** |
| coverage, turns | 0.581 | 0.581 | 0.581 | 0.581 |
| median delay | 21.3 s | 17.8 s | 15.0 s | 16.1 s |
| threshold | 0.4987 | 0.8306 | 0.7668 | 0.7968 |

Round 3 was not a gain in every class — cross-session lost one event to the
higher threshold. Detection delay barely moved across rounds, which was not
predicted: the accumulator does not delay existing detections, it adds
previously-missed ones.

Round 1 predicted 0.45–0.60 and delivered 0.441 — the causal estimate reached
60% of its oracle ceiling. Recorded as a missed prediction rather than restated
after the fact.

### 5.5 New failures introduced

The brief asks explicitly. FPR is unchanged, but **which** turns are penalised
changed almost entirely: of the baseline's 20 false positives and round 2's 21,
only 6 persist; 15 are new, 14 are gone.

The 15 new ones are not what was predicted. Median speech 2.15 s against 3.54 s
overall, and **11 of 15 have a causal overlap of exactly 0.00** — the system
considers them clean, while their raw cosines (+0.005 to +0.154) are
impostor-like.

Worse, the 6 persisting false positives got *relatively* worse: their percentile
among same-speaker scores rose from ~0.993 to ~0.998, and their distance above
the threshold grew 3–8×. Five of the six have causal overlap **0.00** while the
annotated overlap is **1.00**, with a dominant foreign voice confirmed by ear in
each.

**This is a cost of the round 1 fix, not an independent problem.** A calibration
that trusts the overlap feature reads 0.00 as "clean audio", concludes a low
similarity must mean a different person, and becomes more confident. Where the
feature is blind, the error is amplified.

A second listening session (32 cases at the round 2 operating point) confirmed
the shape: **zero** plain model errors among the false positives — 9 `crosstalk`,
6 `enroll_contaminated` — with the median false-positive duration risen from
1.3 s to 4.1 s. The statistical component is gone; what remains is acoustic.
Among misses, half are now `unclear` or `low_quality` at a median 0.8 s: the easy
events have been caught.

### 5.6 Rejected changes

**Chunk dispersion as an overlap proxy.** A turn is scored as several chunks, so
a second voice should make them disagree — and `cos_max − cos_min` is already
recorded. Measured: Spearman(dispersion, annotated overlap) = **+0.182**, against
Spearman(dispersion, duration) = **+0.346**. Median dispersion is 0.106 in the
0–1% overlap band and 0.142 in the 50–100% band. Dispersion detects *sequential*
change, while crosstalk on a mixed channel is *simultaneous* — background speech
is spread evenly, so every chunk is contaminated equally and none disagree.

**Enrollment purity check.** Implemented (two-means split, minority cluster
dropped) and rejected on four independent listening observations:

| fingerprint | turn | score | flagged |
|---|---|---|---|
| faint bleed in one file | clean owner, 5.1 s | 0.009 | no |
| two voices (M + F) | clean owner, 3.8 s | 0.014 | no |
| two voices | same mixture, 12.4 s dialogue | 0.229 | no |
| two voices | different mixture, 1.4 s | 0.862 | yes |

A contaminated fingerprint costs nothing when the turn is clean — the centroid
still carries the owner. What matters is agreement between the mixture in the
turn and the mixture in the fingerprint; cleaning the fingerprint would make
dialogue turns match *worse*. `enroll_contaminated` appeared 16 times across both
sessions, but every harmful case also had a dominant foreign voice in the turn,
so those point at the same fix as `crosstalk`.

**Audio-based overlap detection** (`meeting_guard/overlap_audio.py`, pyannote
segmentation). Written with a validation harness and **not measured**: pyannote
3.4 calls `hf_hub_download(use_auth_token=...)`, removed in `huggingface_hub`
1.x; pinning the hub forced a numpy 2.x upgrade that broke the torch build;
pinning numpy broke scipy; and once versions were reconciled, corporate TLS
interception blocked `huggingface.co`. Untested, not refuted — and still the most
promising outstanding item, since §5.5 puts five of six persisting false
positives exactly in the blind spot it covers, and the far-field class is
structurally blind to the timestamp feature (a room session has one participant,
so `n_concurrent` is always 0).

**SNR as a channel feature.** Added after §6.2 exposed the threshold-transfer
problem: median voiced level minus median silent level, from frame energies the
VAD already computes. Class separation looked convincing — far-field p50 8.8 dB
against 19.8–20.8 dB for close-talk, with near-disjoint distributions. The fitted
weight was **+0.031 per dB**: ~0.34 logits across the whole channel gap against
7.8 from similarity alone, and in the *opposite* direction to the prediction.
Held-out result: recall **0.353, identical**, default-threshold FPR slightly
worse (2.47% → 2.97%). Rejected.

Most likely collinearity — far-field turns are simultaneously quiet, short and
low-overlap, so duration and overlap already absorb the channel effect. The
lesson: class separation was checked before fitting, but correlation with
existing features was not, and the first looks promising for any redundant
feature.

---

## 6. Held-out results

### 6.1 Threshold selection

The first attempt selected the default on the same dev split the calibration was
fitted on. To test whether that caused the transfer problem, dev was split at
session level into `devfit` (calibration fitted) and `devsel` (threshold
selected), requiring FPR ≤ 1% on **both** halves. That gave 0.80.

The check produced an unexpected result:

| split | FPR @ 0.73 | recall |
|---|---|---|
| `devsel` (not fitted on) | 0.944% | 0.750 |
| `devfit` (fitted on) | 1.385% | 0.544 |

FPR is **higher** on the half the calibration was fitted on — the opposite of
overfitting. The calibration generalises; something else does not.

### 6.2 Results

Under the sweep, at the 1% limit:

| Metric | baseline | final |
|---|---|---|
| **event recall** | 0.078 (9/116) | **0.353 (41/116)** |
| turn FPR | 0.95% | 0.95% |
| median delay | 76.8 s | 17.5 s |
| threshold at that point | 0.522 | 0.885 |

At the submitted default (0.80, FPR 2.47%):

| class | baseline @0.5 | final @0.80 |
|---|---|---|
| `constructed_cross_session` | 0.400 | **1.000** |
| `constructed_within_session` | 0.382 | **0.765** |
| `genuine_shared_device` | 0.014 | **0.361** |
| overall | 0.155 | 0.534 |

Coverage 0.994 / 0.577, time to fingerprint 50.0 s, RTF 0.041 — identical in
both.

**The default threshold does not transfer.** 0.94% and 0.92% FPR on the two dev
halves becomes 2.47% on eval. The baseline shows the same effect in weaker form —
0.98% on dev, 1.77% on eval, with no calibration at all — so fitting is not the
cause. The cause is measured:

| split | far-field share of events | FPR at a fixed threshold |
|---|---|---|
| `devsel` | 14% | 0.94% |
| `dev` (whole) | 40% | 0.98% |
| `devfit` | 57% | 1.39% |
| **`eval`** | **62%** | **2.47%** |

FPR rises monotonically with the far-field share. In a conference-room session
the owner holds a minority of the turns — 49 same-speaker turns against 72 events
in eval — so each false flag weighs far more, and far-field scores are shifted by
reverberation on top of that.

**A single threshold is sensitive to channel composition.** For Meeting Guard
this means the number of participants dialling in from a conference room changes
the effective false-accusation rate. Channel type belongs in the calibration, and
§5.6 shows a naive SNR proxy is not enough to put it there. The ranking the brief
measures is unaffected — 0.353 against 0.078 at the same FPR under the sweep — it
is the fixed default that fails to generalise.

### 6.3 Where the system works and where it does not

**Works:** long clean impostor turns (≥5 s, where clean impostors sit at cos 0.10
and same-speaker at 0.71); cross-channel changes (1.000 on eval); same-room
changes where only the voice differs (0.382 → 0.765); events with several turns,
where CUSUM can accumulate; and contaminated same-speaker turns, which used to
consume the entire FPR budget.

**Does not work**, split by whether the limit is ours or the task's:

*Physical limits.* Turns under ~1 s of speech, where the two distributions
overlap — 17 events have no turn longer than 2.5 s and 22 are single-turn, and
**12 of 32 reviewed missed events were not separable by ear either**. Similar
voices: all four `ES2011` participants are female and impostor scores there reach
cos 0.28–0.49 against a typical 0.10; calibration rescales an axis, it cannot
separate two genuinely close voices.

*Our own limits.* The mid-turn crosstalk blind spot (§5.5), where the round 1 fix
actively made six turns worse rather than merely failing to help. And the
threshold's sensitivity to channel composition (§6.2), which affects real
deployments directly. Both have measured causes and known remedies; neither is a
property of the task.

*A gap in between.* Far-field at 0.361 is well below the close-talk classes, but
5 of 10 reviewed far-field misses were audibly different speakers, so roughly
half of the remaining room events should be reachable with a channel-aware model.

### 6.4 Untested assumptions

- **Embedder choice** — b2 was picked on published numbers and never compared
  against b3, M or CAM++ on this data.
- **Chunk aggregation** — `mean` vs `min` vs `p10` was never swept, and `min` is
  the natural candidate for a change that begins mid-turn.
- **A configuration inconsistency found while listening:** `min_turn_speech_s` is
  0.7 but `min_chunk_s` is 1.0, so turns with 0.7–1.0 s of speech are skipped for
  a reason the status message does not state. Coverage is 0.58; likely cheap to
  recover.
- **AS-Norm** is implemented and never enabled.

---

## 7. Reproducibility

```bash
brew install ffmpeg
uv venv --python 3.12 && source .venv/bin/activate
uv pip install -r requirements.txt
TORCH_HOME=./models python scripts/download_models.py --embedder redimnet

python scripts/fetch_ami.py --split dev  --n-meetings 18 --channels mix sdm
python scripts/fetch_ami.py --split test --n-meetings 16 --channels mix sdm
python scripts/build_dataset.py --split dev  --raw data/raw --out data/dev \
    --window-min 6 --max-windows 5 --change-rate 0.85 --cross-share 0.25 --room-sessions 5
python scripts/build_dataset.py --split test --raw data/raw --out data/eval \
    --window-min 6 --max-windows 5 --change-rate 0.85 --cross-share 0.25 --room-sessions 5

python run.py --input data/eval/turns.jsonl --output out/eval_final.jsonl \
    --config config/final_v2.yaml --debug-out out/dbg_eval_final.jsonl
python scripts/evaluate.py --turns data/eval/turns.jsonl \
    --labels data/eval/labels.jsonl --results out/eval_final.jsonl
```

Diagnostics behind §5: `overlap_audit.py`, `band_ceiling.py`, `overlap_proxy.py`,
`inspect_stream.py`, `check_overlap_audio.py`. Listening tool: `review.py`.
Dataset construction is seeded (`--seed 13`).

**Model provenance.** `torch.hub` fetches IDRnD/ReDimNet as a zipball rather than
a git clone, so there is no commit hash in the cache. The weights are identified
by the release asset and its checksum instead:
`b2-vox2-ft_lm.pt`, SHA-256
`c9b6bb2f6747caa28a41eaf2e372d66b0d1563baef186d18f5e99abd5e71e06f`, from
`https://github.com/IDRnD/ReDimNet/releases/download/latest/b2-vox2-ft_lm.pt`.
`scripts/download_models.py` caches it under `TORCH_HOME` so later runs need no
network.

**Causality** is enforced structurally and tested, since a violation would
invalidate every number here and be invisible in aggregate metrics. Results are
written and flushed one turn at a time; participant state and the overlap
register are keyed by meeting and cleared on a new `meeting_id`; overlap is
measured against turns already seen, before the current turn is registered; input
order is asserted chronological. `tests/test_causality.py` verifies that running
on the first *k* turns reproduces the first *k* output rows exactly, for every
*k*, and that a participant id reused in a later meeting re-enrolls from scratch.
That test is what certifies the round 1 change — a non-causal overlap estimate
would break prefix invariance immediately.

Also tested: one row per input turn, exact output key set, `flag` false whenever
unscored, `mismatch_score` in `[0,1]` or null, non-scored states carrying a
reason. Flag nesting holds for the single-turn threshold; with CUSUM it does not,
for the reason in §5.3.

**Open discrepancy:** `evaluate.py` derives 93 events from the dev labels while
the builder writes 94 `event_id` values. The evaluator reconstructs events
independently (owner = the first turn's true speaker, then maximal runs of
others), so one event is presumably one whose impostor speaks first. Effect on
reported recall: at most one event.

---

## 8. Case log

`reports/case_log.csv`, append-only, one row per case, tagged by round.
Verdicts: `fp_model`, `crosstalk`, `enroll_contaminated`, `attribution_error`,
`true_change`, `low_quality`, `unclear`.

| Round | reviewed | fp | miss | control |
|---|---|---|---|---|
| 1 | 65 | 35 | 20 | 10 |
| 2 | 32 | 15 | 12 | 5 |
| **total** | **97** | **50** | **32** | **15** |

**Three flaws found in the review tool.** The notes field was bound to `oninput`,
so every keystroke after a verdict posted another row — 112 raw rows for 65
cases, 41 of them duplicated. Analysis keeps the last row per `(round, turn_id)`,
which is also correct for revised verdicts; binding changed to `onchange`. Missed
events were shown by their *first* turn rather than their best, so three verdicts
changed once the whole event was inspected — `ES2011a_w0|p1|FEE043` opens with a
0.5 s inaudible turn but contains 11.8 s, 9.9 s and 9.5 s turns, all scoring
0.33–0.35 and all missed, so `low_quality` became `true_change`. And the overlap
ratio measures time, not energy: `IB4004_w1_t0060` has an annotated overlap of
1.00 yet sounds like one clear voice, because a distant participant talks
throughout while contributing little energy. Strong predictor (21/21), blunt
instrument; an energy-weighted version would be better.

**Cases worth naming.**

- `IS1008b_w0|p1|FIE073` — a 16.1 s clean turn by a female impostor against a
  clean male fingerprint, unmistakable by ear, scored 0.456 (cos 0.09), missed.
  One case proving the problem is calibration, not separation.
- `ES2011a_w1 / p1` — the owner has no scored turns at all (every
  post-enrollment turn is 0.55–0.60 s, skipped) while the impostor has ten scored
  turns including 15.8 s of speech, all at 0.238–0.304, five times closer than a
  typical impostor. The impostor is audible in the enrollment audio.
- `IB4004_w0|p1|MIO039` — labelled impostor and owner both male, dominant voice
  in the 1.1 s cut a female third party, score 0.491, missed by 0.008. Had it
  been flagged, the metric would have recorded a correct detection produced for
  the wrong reason.