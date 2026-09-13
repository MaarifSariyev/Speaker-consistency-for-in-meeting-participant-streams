#!/usr/bin/env python3
"""Download AMI meetings and diarization references directly from the mirrors.

    # dev pool (18 meetings, Mix-Headset + far-field)
    python scripts/fetch_ami.py --split dev --n-meetings 8 --channels mix sdm

    # eval pool (16 meetings)
    python scripts/fetch_ami.py --split test --n-meetings 6 --channels mix sdm

Sources
  audio       https://groups.inf.ed.ac.uk/ami/AMICorpusMirror/amicorpus/
              {uri}/audio/{uri}.Mix-Headset.wav      -- mix of the close-talk headsets
              {uri}/audio/{uri}.Array1-01.wav        -- single distant microphone
  references  https://raw.githubusercontent.com/BUTSpeechFIT/AMI-diarization-setup/
              master/only_words/rttms/{split}/{uri}.rttm

The references are derived from AMI manual annotations v1.6.2: all words count as
speech, adjacent words of the same speaker are merged, and pauses are never
merged across. RTTM speaker labels are global AMI speaker ids (e.g. FEE041), so
the same person keeps the same label across meetings -- which is what makes a
speaker-disjoint split verifiable.

The train/dev/test lists come from the Full-corpus-ASR partition, which is
already speaker-disjoint; using them means the split does not have to be
re-derived and can be cited.

AMI is distributed under CC BY 4.0. Attribution: J. Carletta et al., "The AMI
Meeting Corpus: A pre-announcement", MLMI 2005.
"""
from __future__ import annotations

import argparse
import json
import sys
import urllib.error
import urllib.request
from pathlib import Path

AMI_MIRROR = "https://groups.inf.ed.ac.uk/ami/AMICorpusMirror/amicorpus"
RTTM_BASE = (
    "https://raw.githubusercontent.com/BUTSpeechFIT/AMI-diarization-setup/master"
)
LIST_URL = f"{RTTM_BASE}/lists/{{split}}.meetings.txt"
RTTM_URL = f"{RTTM_BASE}/only_words/rttms/{{split}}/{{uri}}.rttm"
UEM_URL = f"{RTTM_BASE}/uems/{{split}}/{{uri}}.uem"

CHANNELS = {
    "mix": "Mix-Headset",       # close-talk mix: one dominant speaker per turn
    "sdm": "Array1-01",         # far field: the whole room on one channel
}
LICENCE = "CC BY 4.0"
CITATION = (
    "J. Carletta et al., The AMI Meeting Corpus: A pre-announcement, MLMI 2005"
)


def fetch(url: str, dest: Path, quiet: bool = False) -> bool:
    """Download unless already present and non-empty."""
    if dest.exists() and dest.stat().st_size > 0:
        if not quiet:
            print(f"  have  {dest.name} ({dest.stat().st_size / 1e6:.1f} MB)")
        return True
    dest.parent.mkdir(parents=True, exist_ok=True)
    tmp = dest.with_suffix(dest.suffix + ".part")
    try:
        with urllib.request.urlopen(url, timeout=120) as resp, tmp.open("wb") as fh:
            total = int(resp.headers.get("Content-Length") or 0)
            done = 0
            while chunk := resp.read(1 << 20):
                fh.write(chunk)
                done += len(chunk)
                if total and not quiet:
                    pct = 100 * done / total
                    print(f"\r  get   {dest.name} {pct:5.1f}%", end="", flush=True)
        if not quiet:
            print(f"\r  get   {dest.name} ({done / 1e6:.1f} MB)      ")
        tmp.rename(dest)
        return True
    except (urllib.error.HTTPError, urllib.error.URLError, TimeoutError) as exc:
        tmp.unlink(missing_ok=True)
        print(f"  FAIL  {dest.name}: {exc}", file=sys.stderr)
        return False


def read_list(split: str, cache: Path) -> list[str]:
    dest = cache / f"{split}.meetings.txt"
    if not fetch(LIST_URL.format(split=split), dest, quiet=True):
        raise SystemExit(f"could not fetch meeting list for split '{split}'")
    return [l.strip() for l in dest.read_text().splitlines() if l.strip()]


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--split", choices=["train", "dev", "test"], required=True)
    p.add_argument("--out", default="data/raw", help="root for amicorpus/ and refs/")
    p.add_argument("--n-meetings", type=int, default=8, help="take the first N from the list")
    p.add_argument("--meetings", nargs="*", default=None, help="explicit meeting ids, overrides --n-meetings")
    p.add_argument("--channels", nargs="+", default=["mix"], choices=sorted(CHANNELS))
    p.add_argument("--list-only", action="store_true", help="print the available meeting ids and exit")
    args = p.parse_args()

    root = Path(args.out)
    refs = root / "refs" / args.split
    meetings = args.meetings or read_list(args.split, root / "refs")

    if args.list_only:
        print(f"{args.split}: {len(meetings)} meetings")
        print(" ".join(meetings))
        return 0

    if not args.meetings:
        meetings = meetings[: args.n_meetings]

    print(f"{args.split}: fetching {len(meetings)} meetings, channels={args.channels}")
    manifest = {
        "split": args.split,
        "licence": LICENCE,
        "citation": CITATION,
        "reference_source": RTTM_BASE,
        "audio_source": AMI_MIRROR,
        "meetings": {},
    }
    failures = []
    for uri in meetings:
        print(uri)
        entry: dict[str, str] = {}
        rttm = refs / f"{uri}.rttm"
        if fetch(RTTM_URL.format(split=args.split, uri=uri), rttm):
            entry["rttm"] = str(rttm)
            entry["rttm_url"] = RTTM_URL.format(split=args.split, uri=uri)
        else:
            failures.append(f"{uri}:rttm")
        fetch(UEM_URL.format(split=args.split, uri=uri), refs / f"{uri}.uem", quiet=True)

        for ch in args.channels:
            name = CHANNELS[ch]
            url = f"{AMI_MIRROR}/{uri}/audio/{uri}.{name}.wav"
            dest = root / "amicorpus" / uri / "audio" / f"{uri}.{name}.wav"
            if fetch(url, dest):
                entry[ch] = str(dest)
                entry[f"{ch}_url"] = url
            else:
                failures.append(f"{uri}:{ch}")
        manifest["meetings"][uri] = entry

    man_path = root / f"sources_{args.split}.json"
    man_path.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    print(f"\nmanifest: {man_path}")
    if failures:
        print(f"{len(failures)} failed: {failures}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())