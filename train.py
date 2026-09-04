"""
Local training entry point for DINOv3-IML.

This wrapper imports the repository's model package before delegating to
IMDLBenCo so custom models are registered in MODELS.
"""

import os
import runpy
import hashlib
import json
from pathlib import Path

import torch

import models  # noqa: F401


def _enable_compact_checkpoints() -> None:
    """Keep one latest and one best checkpoint on space-constrained runners.

    IMDL-BenCo normally writes a new, full-backbone checkpoint for every new
    best epoch.  ``DINOIML_COMPACT_CHECKPOINTS=1`` preserves the exact model,
    optimizer, scaler, and selection behavior while atomically overwriting two
    files: ``checkpoint-latest.pth`` for periodic saves and
    ``checkpoint-best.pth`` for metric improvements.  The pinned IMDL-BenCo
    patch in ``patches/imdlbenco_compact_resume.patch`` supplies an explicit
    checkpoint role and persists the all-run best metric across resume.
    """
    if os.environ.get("DINOIML_COMPACT_CHECKPOINTS") != "1":
        return

    from IMDLBenCo.training_scripts.utils import misc

    original_save_model = misc.save_model

    resolved_config_path = os.environ.get("DINOIML_RESOLVED_CONFIG_PATH")
    if not resolved_config_path:
        raise RuntimeError(
            "DINOIML_COMPACT_CHECKPOINTS=1 requires "
            "DINOIML_RESOLVED_CONFIG_PATH"
        )
    resolved_config_bytes = Path(resolved_config_path).read_bytes()
    resolved_config = json.loads(resolved_config_bytes)
    resolved_config_sha256 = hashlib.sha256(resolved_config_bytes).hexdigest()

    def compact_save_model(
        args, epoch, model, model_without_ddp, optimizer, loss_scaler
    ):
        if loss_scaler is None:
            return original_save_model(
                args, epoch, model, model_without_ddp, optimizer, loss_scaler
            )

        role = getattr(args, "dinoiml_checkpoint_role", None)
        if role not in {"latest", "best"}:
            raise RuntimeError(
                "Pinned IMDLBenCo compact-resume patch is missing: "
                f"invalid checkpoint role {role!r}"
            )
        best_metric = float(
            getattr(args, "dinoiml_best_evaluate_metric_value", 0.0)
        )
        checkpoint_path = Path(args.output_dir) / f"checkpoint-{role}.pth"
        temporary_path = checkpoint_path.with_suffix(".pth.tmp")
        if not misc.is_main_process():
            return
        payload = {
            "model": model_without_ddp.state_dict(),
            "optimizer": optimizer.state_dict(),
            "epoch": epoch,
            "scaler": loss_scaler.state_dict(),
            "args": args,
            "checkpoint_role": role,
            "dinoiml_best_evaluate_metric_value": best_metric,
            "resolved_config": resolved_config,
            "resolved_config_sha256": resolved_config_sha256,
        }
        checkpoint_path.parent.mkdir(parents=True, exist_ok=True)
        torch.save(payload, temporary_path)
        os.replace(temporary_path, checkpoint_path)
        print(
            f"Compact checkpoint saved: role={role} epoch={epoch} "
            f"best_metric={best_metric:.8f} path={checkpoint_path}"
        )

    misc.save_model = compact_save_model


if __name__ == "__main__":
    _enable_compact_checkpoints()
    runpy.run_module("IMDLBenCo.training_scripts.train", run_name="__main__")
