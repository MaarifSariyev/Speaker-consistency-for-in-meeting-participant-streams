# Speaker consistency for in-meeting participant streams

Detects when a different person speaks under an existing participant ID within a
single meeting, using a voice fingerprint built from that participant's own
earlier turns. No enrollment database, no reference recording, no training.
CPU-only inference.

**Dataset:** prepared audio, turns and labels (~1.1 GB) are distributed
separately: https://drive.google.com/file/d/16fls7ry7dZgu4qVCKBIKV2jBJCYcII13/view?usp=sharing
Metadata is in `dataset_meta/`; `scripts/fetch_ami.py` and
`scripts/build_dataset.py` reproduce the full set from the AMI mirror.

## Status

Complete. Three evidence-driven revision rounds, plus two further changes that
were measured and rejected. Held-out results, under the threshold sweep at the
1% turn-level FPR limit:

| Metric | baseline | final | change |
|---|---|---|---|
| event recall | 0.078 (9/116) | **0.353 (41/116)** | **4.5x** |
| turn FPR | 0.95% | 0.95% | - |
| median detection delay | 76.8 s | 17.5 s | -59 s |
| coverage, turns | 0.577 | 0.577 | - |
| real-time factor (CPU) | 0.041 | 0.041 | - |

Submitted configuration: `config/final_v2.yaml`. Full account of how it was
arrived at, including what was rejected and what does not generalise:
`reports/investigation.md`.

## Setup

```bash
brew install ffmpeg                  # pyannote 4.x dropped sox/soundfile I/O
uv venv --python 3.12 && source .venv/bin/activate
uv pip install -r requirements.txt
TORCH_HOME=./models python scripts/download_models.py --embedder redimnet
```

`torchaudio.load` is deliberately not used anywhere; audio is read with
soundfile and resampled with soxr (falling back to scipy, then to linear
interpolation). Sample rates of 16 kHz and 48 kHz are both accepted; everything
is resampled to 16 kHz because that is what the embedding models expect.

## Run

```bash
python run.py --input turns.jsonl --output results.jsonl --threshold 0.5
```

Options: `--config config/default.yaml`, `--embedder {redimnet,ecapa,dummy}`,
`--debug-out debug.jsonl` (per-turn diagnostics, kept out of `results.jsonl` so
the submitted output matches the required schema exactly), `--limit N`.

A run summary including wall-clock time, audio duration and real-time factor is
printed to stderr.

## Verify

```bash
python -m pytest tests -q            # or: python tests/test_causality.py
python scripts/make_smoke_dataset.py --out data/smoke
python run.py --input data/smoke/turns.jsonl --output out/results.jsonl --embedder dummy
python scripts/evaluate.py --turns data/smoke/turns.jsonl \
    --labels data/smoke/labels.jsonl --results out/results.jsonl
```

The smoke dataset is synthetic tone-based audio for wiring only. It is not
evidence about accuracy, and the `dummy` embedder carries no real speaker
discrimination — its score scale is arbitrary, so the 0.5 default threshold is
meaningless there.

## Dataset

```bash
python scripts/fetch_ami.py --split dev  --n-meetings 12 --channels mix sdm
python scripts/fetch_ami.py --split test --n-meetings 10 --channels mix sdm

python scripts/build_dataset.py --split dev  --raw data/raw --out data/dev \
    --window-min 8 --max-windows 3 --change-rate 0.6 --cross-share 0.3 --room-sessions 6
python scripts/build_dataset.py --split test --raw data/raw --out data/eval \
    --window-min 8 --max-windows 3 --change-rate 0.6 --cross-share 0.3 --room-sessions 6
```

Source: AMI Meeting Corpus (CC BY 4.0), audio from the Edinburgh mirror,
diarization references from BUTSpeechFIT/AMI-diarization-setup (`only_words`,
derived from manual annotations v1.6.2). RTTM speaker labels are global AMI
speaker ids, so the same person keeps the same label across meetings and the
speaker-disjoint claim is checkable. `--split dev` and `--split test` use AMI's
own Full-corpus-ASR lists, which are speaker-disjoint by construction.
`fetch_ami.py` writes `sources_<split>.json` with every URL, the licence and the
citation.

`stats.json` reports source meetings, sessions, turns, hours, speakers,
participants, events per class, impostor turns versus same-speaker turns,
sample rates and the count of sub-second turns.

Two things to watch when choosing the mix:

- **Room events are numerous.** In a conference-room session every run of
  non-owner speech is one event, so an 8-minute far-field window yields roughly
  15–20 events while a close-talk session yields one. Left unchecked the
  far-field class dominates the headline recall, so report recall per class
  (`evaluate.py` does) and treat the aggregate as a weighted, not neutral,
  number.
- **One change per constructed session.** A held-back impostor gets no
  participant slot, so a four-speaker window supports one change. More
  constructed events therefore means more meetings and more windows, not a
  higher `--change-rate`.

## Design

```
turn -> load 16k mono -> VAD -> speech chunks (3s / 1.5s hop)
     -> embeddings -> enrollment state machine
     -> cosine vs centroid -> [AS-Norm] -> [QMF calibration] -> mismatch_score
     -> threshold [+ CUSUM] -> flag
```

Decisions worth stating:

- **Speech seconds, not `duration_ms`.** Every gate and quality feature uses
  VAD-measured speech. An 8 s turn can hold 1 s of speech, and at a 1 % FPR
  budget that difference decides whether a turn is scorable.
- **Chunk-level scoring.** Attentive statistics pooling aggregates globally, so
  a turn containing two voices yields one blended embedding. Scoring 3 s chunks
  against the fingerprint keeps a within-turn change visible. The aggregation
  mode (`mean` / `min` / `p10`) is a config knob because the tradeoff against
  crosstalk is exactly what needs measuring.
- **Enrollment can fail.** If a participant never accumulates enough speech
  they stay `enrolling` and their turns are never scored — reported as coverage
  rather than hidden. Suppressing decisions is not an improvement.
- **Baseline is plain on purpose.** Cosine, mean aggregation, parameter-free
  monotone map to `[0, 1]`, fixed threshold. Score normalisation, quality-aware
  calibration, enrollment purity checks, centroid adaptation and sequential
  decisions are all implemented but disabled, so each can be switched on as a
  measured revision with a before/after number attached.
- **Calibration never touches eval.** AS-Norm cohorts and QMF weights are
  fitted offline on dev-split speakers only and loaded from config; nothing is
  fitted at inference time.

## Causality

The task forbids using later audio to change earlier outputs. This is enforced
structurally and tested:

- results are written and flushed one turn at a time;
- participant state is keyed `(meeting_id, participant_id)` and cleared when a
  new `meeting_id` appears;
- input order is asserted chronological per meeting;
- `tests/test_causality.py` checks that running on the first *k* turns
  reproduces the first *k* rows byte-for-byte, for every *k*, and that a
  participant ID reused in a later meeting re-enrolls from scratch.

Also tested: one output row per input turn, exact output key set, `flag` false
whenever unscored, `mismatch_score` in `[0, 1]` or null, non-scored states carry
a reason, and flag sets are nested as the threshold decreases.

## Metrics

`scripts/evaluate.py` reports event recall, turn-level FPR, coverage
(participants and turns), median time to fingerprint, median detection delay,
recall broken down by event source, and a threshold sweep with the best
operating point under the 1 % FPR limit. Undefined metrics are reported as
`unavailable`, never as zero.

Events are derived from labels, not from system output: a participant's owner is
the true speaker of their first turn, and each maximal run of turns by anyone
else is one event. Events falling entirely in `enrolling` or `skipped` turns
count as misses.

## Layout

```
run.py                        required CLI entrypoint
config/default.yaml           documented defaults, all revision knobs visible
meeting_guard/
  schemas.py                  Turn / Result, status enum, JSONL I/O + validation
  audio.py                    loading, resampling, energy VAD, chunking
  embedder.py                 ReDimNet / ECAPA / dummy behind one interface
  enrollment.py               per-participant fingerprint state machine
  scoring.py                  similarity aggregation, AS-Norm, calibration
  policy.py                   threshold and sequential (CUSUM) decision
  pipeline.py                 causal orchestration, meeting resets, errors
scripts/
  build_dataset.py            corpus -> turns.jsonl + labels.jsonl  (stub)
  make_smoke_dataset.py       synthetic dataset for wiring checks
  download_models.py          cache weights for offline runs
  evaluate.py                 metrics harness
tests/
  synthetic.py                fake meetings, no audio or weights needed
  test_causality.py           causality and output-contract tests
```

## Known limitation

The shipped default threshold does not transfer across splits whose channel
composition differs: 0.94% FPR on dev becomes 2.47% on eval. The cause is
measured, not guessed — far-field events are 14%, 57% and 62% of the three
splits, and FPR rises monotonically with that share, because in a
conference-room session the owner holds a minority of the turns. Under the
threshold sweep the ranking is unaffected. See `reports/investigation.md` §7.3.

## Next

1. Audio-based overlapped-speech detection (`meeting_guard/overlap_audio.py`,
   written and unmeasured): five of six persisting false positives sit exactly in
   the blind spot of the timestamp-based feature.
2. A channel-aware calibration feature. A naive SNR proxy was tried and rejected
   for collinearity with duration and overlap (§6.5).
3. Embedder comparison: b2 was chosen on published numbers and never validated
   against b3, M or CAM++ on this data.
