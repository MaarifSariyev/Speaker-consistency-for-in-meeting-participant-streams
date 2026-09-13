#!/usr/bin/env python3
"""Fetch and cache model weights once, so inference runs offline afterwards.

    TORCH_HOME=./models python scripts/download_models.py --embedder redimnet

Record the resolved cache path and the torch.hub commit in the report: the
submission must be reproducible from a cold machine.
"""
from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))


def main() -> int:
    p = argparse.ArgumentParser()
    p.add_argument("--embedder", default="redimnet", choices=["redimnet", "ecapa"])
    p.add_argument("--model-name", default="b2")
    p.add_argument("--train-type", default="ft_lm")
    p.add_argument("--dataset", default="vox2")
    args = p.parse_args()

    print(f"TORCH_HOME={os.environ.get('TORCH_HOME', '<default ~/.cache/torch>')}")
    from meeting_guard.embedder import build_embedder  # noqa: PLC0415

    if args.embedder == "redimnet":
        emb = build_embedder(
            "redimnet",
            model_name=args.model_name,
            train_type=args.train_type,
            dataset=args.dataset,
        )
    else:
        emb = build_embedder("ecapa")
    print(f"ok: {emb.name}, embedding dim {emb.dim}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
