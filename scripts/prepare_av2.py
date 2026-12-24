"""Download and cache part of an Argoverse 2 motion forecasting split."""

import argparse
from pathlib import Path

from diffusedrive.data.av2 import prepare

if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--split", choices=["train", "val"], required=True)
    ap.add_argument("--limit", type=int, required=True)
    ap.add_argument("--root", type=Path, default=Path("data/av2"))
    ap.add_argument("--workers", type=int, default=8)
    args = ap.parse_args()
    n = prepare(args.split, args.limit, args.root, args.workers)
    print(f"[av2] {args.split}: {n} scenarios in {args.root / args.split}")
