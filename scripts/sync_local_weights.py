#!/usr/bin/env python3
"""Download/cache FTCN and YuNet checkpoints locally into outputs/weights/ ($0.00, zero Modal)."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
for p in (REPO_ROOT / "src", REPO_ROOT):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))

from gpu_worker.adapters import sync_checkpoint  # noqa: E402


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Sync FTCN and YuNet checkpoints locally into outputs/weights/.")
    parser.add_argument("--weights-dir", type=Path, default=REPO_ROOT / "outputs" / "weights")
    parser.add_argument("--refs-dir", type=Path, default=None)
    args = parser.parse_args(argv)

    args.weights_dir.mkdir(parents=True, exist_ok=True)
    for name in ("ftcn_tt", "yunet"):
        info = sync_checkpoint(name, weights_dir=args.weights_dir, refs_dir=args.refs_dir)
        mb = info["size_bytes"] / (1024 * 1024)
        print(f"[{info['status']}] {name}: {info['path']} ({mb:.2f} MB)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
