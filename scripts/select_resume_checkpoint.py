#!/usr/bin/env python3
"""Select the newest compatible compact checkpoint for an interrupted run."""

from __future__ import annotations

import argparse
import hashlib
import json
import math
from pathlib import Path

import torch


def select_checkpoint(
    candidates: list[Path], resolved_config_path: Path
) -> tuple[Path, int]:
    config_bytes = resolved_config_path.read_bytes()
    config_sha256 = hashlib.sha256(config_bytes).hexdigest()
    resolved_config = json.loads(config_bytes)
    compatible: list[tuple[int, int, Path]] = []
    for candidate in candidates:
        if not candidate.is_file():
            continue
        checkpoint = torch.load(
            candidate,
            map_location="cpu",
            mmap=True,
            weights_only=False,
        )
        if not isinstance(checkpoint, dict):
            raise RuntimeError(f"checkpoint is not a dictionary: {candidate}")
        role = checkpoint.get("checkpoint_role")
        if role not in {"latest", "best"}:
            raise RuntimeError(f"invalid checkpoint role {role!r}: {candidate}")
        expected_name = f"checkpoint-{role}.pth"
        if candidate.name != expected_name:
            raise RuntimeError(
                f"checkpoint role/name mismatch: role={role!r} path={candidate}"
            )
        stored_sha256 = checkpoint.get("resolved_config_sha256")
        if stored_sha256 != config_sha256:
            raise RuntimeError(
                "checkpoint/config SHA-256 mismatch: "
                f"path={candidate} checkpoint={stored_sha256!r} "
                f"config={config_sha256}"
            )
        if checkpoint.get("resolved_config") != resolved_config:
            raise RuntimeError(
                f"embedded resolved config differs from external config: {candidate}"
            )
        best_metric = checkpoint.get("dinoiml_best_evaluate_metric_value")
        if (
            isinstance(best_metric, bool)
            or not isinstance(best_metric, (int, float))
            or not math.isfinite(float(best_metric))
        ):
            raise RuntimeError(
                f"invalid all-run best metric {best_metric!r}: {candidate}"
            )
        epoch = checkpoint.get("epoch")
        if not isinstance(epoch, int) or isinstance(epoch, bool) or epoch < 0:
            raise RuntimeError(f"invalid checkpoint epoch {epoch!r}: {candidate}")
        # Prefer latest only when both roles describe the same epoch.
        role_tiebreak = 1 if role == "latest" else 0
        compatible.append((epoch, role_tiebreak, candidate.resolve()))
    if not compatible:
        raise RuntimeError("no checkpoint candidates exist")
    epoch, _, path = max(compatible)
    return path, epoch


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--resolved-config", type=Path, required=True)
    parser.add_argument("checkpoint", nargs="+", type=Path)
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    path, epoch = select_checkpoint(args.checkpoint, args.resolved_config)
    print(f"{path}\t{epoch}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
