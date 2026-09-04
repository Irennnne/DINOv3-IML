"""Regression tests for the compact checkpoint state machine.

These tests deliberately replace torch, models, and IMDLBenCo with tiny module
stubs before importing the repository's ``train.py``.  They therefore exercise
the real compact-checkpoint wrapper without constructing a model or requiring
CUDA, PyTorch, PEFT, or IMDLBenCo to be installed.
"""

from __future__ import annotations

import contextlib
import hashlib
import importlib.util
import json
import os
import pickle
import sys
import tempfile
import types
import unittest
import uuid
from pathlib import Path
from types import SimpleNamespace
from unittest import mock


REPO_ROOT = Path(__file__).resolve().parents[1]
TRAIN_WRAPPER = REPO_ROOT / "train.py"
IMDLBENCO_PATCH = REPO_ROOT / "patches" / "imdlbenco_compact_resume.patch"
BEST_METRIC_FIELD = "dinoiml_best_evaluate_metric_value"
ROLE_FIELD = "dinoiml_checkpoint_role"


class _Stateful:
    """Small stand-in for models, optimizers, and AMP scalers."""

    def __init__(self, state):
        self.state = state

    def state_dict(self):
        return self.state


class _CompactRuntime:
    def __init__(self, module, misc, torch_stub, save_calls, original_calls):
        self.module = module
        self.misc = misc
        self.torch = torch_stub
        self.save_calls = save_calls
        self.original_calls = original_calls


@contextlib.contextmanager
def _compact_runtime(resolved_config_path: Path, *, is_main_process: bool = True):
    """Import the real wrapper against dependency stubs and enable compact mode."""

    save_calls: list[Path] = []
    original_calls: list[tuple[tuple, dict]] = []

    torch_stub = types.ModuleType("torch")

    def fake_torch_save(payload, path):
        path = Path(path)
        save_calls.append(path)
        with path.open("wb") as stream:
            pickle.dump(payload, stream)

    torch_stub.save = fake_torch_save

    models_stub = types.ModuleType("models")
    imdlbenco_stub = types.ModuleType("IMDLBenCo")
    training_scripts_stub = types.ModuleType("IMDLBenCo.training_scripts")
    utils_stub = types.ModuleType("IMDLBenCo.training_scripts.utils")
    misc_stub = types.ModuleType("IMDLBenCo.training_scripts.utils.misc")

    # Mark the hierarchy as packages and connect parent/child attributes so the
    # wrapper's ``from IMDLBenCo.training_scripts.utils import misc`` is real.
    imdlbenco_stub.__path__ = []
    training_scripts_stub.__path__ = []
    utils_stub.__path__ = []
    imdlbenco_stub.training_scripts = training_scripts_stub
    training_scripts_stub.utils = utils_stub
    utils_stub.misc = misc_stub

    def original_save_model(*args, **kwargs):
        original_calls.append((args, kwargs))

    misc_stub.save_model = original_save_model
    misc_stub.is_main_process = lambda: is_main_process

    injected_modules = {
        "torch": torch_stub,
        "models": models_stub,
        "IMDLBenCo": imdlbenco_stub,
        "IMDLBenCo.training_scripts": training_scripts_stub,
        "IMDLBenCo.training_scripts.utils": utils_stub,
        "IMDLBenCo.training_scripts.utils.misc": misc_stub,
    }
    module_name = f"dinoiml_train_checkpoint_test_{uuid.uuid4().hex}"
    spec = importlib.util.spec_from_file_location(module_name, TRAIN_WRAPPER)
    if spec is None or spec.loader is None:  # pragma: no cover - importlib guard
        raise RuntimeError(f"Cannot import {TRAIN_WRAPPER}")
    module = importlib.util.module_from_spec(spec)

    environment = {
        "DINOIML_COMPACT_CHECKPOINTS": "1",
        "DINOIML_RESOLVED_CONFIG_PATH": str(resolved_config_path),
    }
    with mock.patch.dict(sys.modules, injected_modules), mock.patch.dict(
        os.environ, environment, clear=False
    ):
        spec.loader.exec_module(module)
        module._enable_compact_checkpoints()
        yield _CompactRuntime(
            module, misc_stub, torch_stub, save_calls, original_calls
        )


def _load_fake_checkpoint(path: Path):
    with path.open("rb") as stream:
        return pickle.load(stream)


_MISSING = object()


def _args(output_dir: Path, *, role=_MISSING, best_metric: float = 0.0):
    values = {
        "output_dir": str(output_dir),
        BEST_METRIC_FIELD: best_metric,
    }
    if role is not _MISSING:
        values[ROLE_FIELD] = role
    return SimpleNamespace(**values)


def _invoke_save(runtime: _CompactRuntime, args, epoch: int):
    runtime.misc.save_model(
        args=args,
        epoch=epoch,
        model=_Stateful({"unused": True}),
        model_without_ddp=_Stateful({"backbone.weight": [1, 2, 3]}),
        optimizer=_Stateful({"step": epoch}),
        loss_scaler=_Stateful({"scale": 65536.0}),
    )


class CompactCheckpointTests(unittest.TestCase):
    def setUp(self):
        self.tempdir = tempfile.TemporaryDirectory()
        self.root = Path(self.tempdir.name)
        self.output_dir = self.root / "output"
        self.resolved_config_path = self.root / "resolved_config.json"
        self.resolved_config_bytes = (
            b'{\n'
            b'  "model": "DINOv3ForensicsLoRA",\n'
            b'  "adaptation": "lora",\n'
            b'  "decoder_type": "conv3",\n'
            b'  "lora_rank": 32,\n'
            b'  "lora_alpha": 64,\n'
            b'  "edge_lambda": 20.0\n'
            b'}\n'
        )
        self.resolved_config_path.write_bytes(self.resolved_config_bytes)

    def tearDown(self):
        self.tempdir.cleanup()

    def test_explicit_latest_and_best_are_separate_and_self_describing(self):
        with _compact_runtime(self.resolved_config_path) as runtime:
            _invoke_save(
                runtime,
                _args(self.output_dir, role="latest", best_metric=0.8125),
                epoch=25,
            )
            _invoke_save(
                runtime,
                _args(self.output_dir, role="best", best_metric=0.84375),
                epoch=28,
            )

            latest = _load_fake_checkpoint(
                self.output_dir / "checkpoint-latest.pth"
            )
            best = _load_fake_checkpoint(self.output_dir / "checkpoint-best.pth")

        self.assertEqual(latest["checkpoint_role"], "latest")
        self.assertEqual(latest["epoch"], 25)
        self.assertEqual(latest[BEST_METRIC_FIELD], 0.8125)
        self.assertEqual(best["checkpoint_role"], "best")
        self.assertEqual(best["epoch"], 28)
        self.assertEqual(best[BEST_METRIC_FIELD], 0.84375)

        expected_fields = {
            "model",
            "optimizer",
            "epoch",
            "scaler",
            "args",
            "checkpoint_role",
            BEST_METRIC_FIELD,
            "resolved_config",
            "resolved_config_sha256",
        }
        self.assertEqual(set(best), expected_fields)
        self.assertEqual(
            best["resolved_config"], json.loads(self.resolved_config_bytes)
        )
        self.assertEqual(
            best["resolved_config_sha256"],
            hashlib.sha256(self.resolved_config_bytes).hexdigest(),
        )
        self.assertEqual(best["model"], {"backbone.weight": [1, 2, 3]})
        self.assertEqual(best["optimizer"], {"step": 28})
        self.assertEqual(best["scaler"], {"scale": 65536.0})

    def test_atomic_overwrite_uses_temp_file_and_preserves_old_on_save_failure(self):
        checkpoint = self.output_dir / "checkpoint-latest.pth"
        temporary = self.output_dir / "checkpoint-latest.pth.tmp"

        with _compact_runtime(self.resolved_config_path) as runtime:
            args = _args(self.output_dir, role="latest", best_metric=0.5)
            _invoke_save(runtime, args, epoch=25)
            original_bytes = checkpoint.read_bytes()

            self.assertEqual(runtime.save_calls, [temporary])
            self.assertFalse(temporary.exists())

            def interrupted_save(payload, path):
                path = Path(path)
                runtime.save_calls.append(path)
                path.write_bytes(b"incomplete temporary checkpoint")
                raise OSError("simulated write interruption")

            runtime.torch.save = interrupted_save
            with self.assertRaisesRegex(OSError, "simulated write interruption"):
                _invoke_save(runtime, args, epoch=50)

            # The interrupted write touched only the temporary path.  The last
            # complete checkpoint remains byte-for-byte intact.
            self.assertEqual(checkpoint.read_bytes(), original_bytes)
            self.assertEqual(temporary.read_bytes(), b"incomplete temporary checkpoint")

            def recovered_save(payload, path):
                path = Path(path)
                runtime.save_calls.append(path)
                with path.open("wb") as stream:
                    pickle.dump(payload, stream)

            runtime.torch.save = recovered_save
            _invoke_save(runtime, args, epoch=75)

        self.assertEqual(_load_fake_checkpoint(checkpoint)["epoch"], 75)
        self.assertFalse(temporary.exists())
        self.assertEqual(runtime.save_calls, [temporary, temporary, temporary])

    def test_non_main_process_does_not_create_or_write_checkpoint(self):
        with _compact_runtime(
            self.resolved_config_path, is_main_process=False
        ) as runtime:
            _invoke_save(
                runtime,
                _args(self.output_dir, role="latest", best_metric=0.7),
                epoch=25,
            )

        self.assertEqual(runtime.save_calls, [])
        self.assertFalse((self.output_dir / "checkpoint-latest.pth").exists())
        self.assertFalse((self.output_dir / "checkpoint-latest.pth.tmp").exists())

    def test_missing_or_invalid_explicit_role_fails_without_writing(self):
        with _compact_runtime(self.resolved_config_path) as runtime:
            cases = (
                ("missing", _args(self.output_dir)),
                ("none", _args(self.output_dir, role=None)),
                ("periodic", _args(self.output_dir, role="periodic")),
                ("uppercase", _args(self.output_dir, role="BEST")),
            )
            for label, args in cases:
                with self.subTest(label=label):
                    with self.assertRaisesRegex(RuntimeError, "invalid checkpoint role"):
                        _invoke_save(runtime, args, epoch=25)

        self.assertEqual(runtime.save_calls, [])
        self.assertFalse(self.output_dir.exists())

    def test_pinned_patch_restores_best_and_worse_resume_eval_cannot_overwrite(self):
        patch_text = IMDLBENCO_PATCH.read_text(encoding="utf-8")
        self.assertIn(
            'best_evaluate_metric_value = getattr(', patch_text
        )
        self.assertIn(
            'args.dinoiml_best_evaluate_metric_value = checkpoint.get(',
            patch_text,
        )
        self.assertIn('args.dinoiml_checkpoint_role = "latest"', patch_text)
        self.assertIn('args.dinoiml_checkpoint_role = "best"', patch_text)

        checkpoint_path = self.output_dir / "checkpoint-best.pth"
        with _compact_runtime(self.resolved_config_path) as runtime:
            _invoke_save(
                runtime,
                _args(self.output_dir, role="best", best_metric=0.91),
                epoch=44,
            )
            before_resume = checkpoint_path.read_bytes()
            checkpoint = _load_fake_checkpoint(checkpoint_path)

            # Minimal simulation of the two patched IMDLBenCo state transitions:
            # load_model restores the persisted value, then train.main seeds its
            # comparison from args rather than resetting it to zero.
            resumed_args = _args(self.output_dir)
            setattr(
                resumed_args,
                BEST_METRIC_FIELD,
                checkpoint.get(BEST_METRIC_FIELD, 0.0),
            )
            restored_best = getattr(resumed_args, BEST_METRIC_FIELD, 0.0)
            worse_evaluation = 0.73
            should_save_worse = worse_evaluation > restored_best
            if should_save_worse:  # pragma: no cover - regression tripwire
                setattr(resumed_args, BEST_METRIC_FIELD, worse_evaluation)
                setattr(resumed_args, ROLE_FIELD, "best")
                _invoke_save(runtime, resumed_args, epoch=48)

            self.assertFalse(should_save_worse)
            self.assertEqual(checkpoint_path.read_bytes(), before_resume)
            self.assertEqual(len(runtime.save_calls), 1)

            # A genuinely better metric must still advance the state and replace
            # the fixed-name best checkpoint.
            better_evaluation = 0.92
            self.assertGreater(better_evaluation, restored_best)
            setattr(resumed_args, BEST_METRIC_FIELD, better_evaluation)
            setattr(resumed_args, ROLE_FIELD, "best")
            _invoke_save(runtime, resumed_args, epoch=52)

        improved = _load_fake_checkpoint(checkpoint_path)
        self.assertEqual(improved["epoch"], 52)
        self.assertEqual(improved[BEST_METRIC_FIELD], 0.92)
        self.assertEqual(len(runtime.save_calls), 2)


if __name__ == "__main__":
    unittest.main()
