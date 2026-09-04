"""Offline regressions for locked backbone weights and IMDLBenCo resume.

The suite travels with this repository.  It stubs heavyweight dependencies and
derives the resume implementation directly from the checked-in patch, so it
does not need PyTorch, PEFT, a GPU, network access, or a sibling IMDLBenCo
checkout.
"""

from __future__ import annotations

import argparse
import ast
import contextlib
import importlib.util
import io
import os
import pickle
import subprocess
import sys
import tempfile
import types
import unittest
import uuid
from pathlib import Path
from types import SimpleNamespace
from unittest import mock


REPO_ROOT = Path(__file__).resolve().parents[1]
DINO3_MODEL_PATH = REPO_ROOT / "models" / "dinov3_forensics_lora.py"
DINO2_MODEL_PATH = REPO_ROOT / "models" / "dinov2_forensics_lora.py"
IMDL_PATCH_PATH = REPO_ROOT / "patches" / "imdlbenco_compact_resume.patch"
TRAIN_LAUNCHER_PATH = REPO_ROOT / "scripts" / "train.sh"


def _load_module(path: Path, injected_modules: dict[str, types.ModuleType]):
    name = f"locked_weight_test_{path.stem}_{uuid.uuid4().hex}"
    spec = importlib.util.spec_from_file_location(name, path)
    if spec is None or spec.loader is None:  # pragma: no cover - importlib guard
        raise RuntimeError(f"cannot import {path}")
    module = importlib.util.module_from_spec(spec)
    with mock.patch.dict(sys.modules, injected_modules, clear=False):
        spec.loader.exec_module(module)
    return module


def _model_dependency_stubs():
    """Build just enough torch/nn/peft surface to execute model __init__."""

    calls = SimpleNamespace(hub=[], loads=[])

    class FakeParameter:
        def __init__(self):
            self.requires_grad = True

    class FakeModule:
        def __init__(self, *args, **kwargs):
            del args, kwargs
            self.training = True

        def train(self, mode=True):
            self.training = mode
            return self

        def eval(self):
            return self.train(False)

        def modules(self):
            yield self

    class FakeConv2d(FakeModule):
        def __init__(self, *args, bias=True, **kwargs):
            super().__init__(*args, **kwargs)
            self.weight = FakeParameter()
            self.bias = FakeParameter() if bias else None

    class FakeBatchNorm2d(FakeModule):
        def __init__(self, *args, **kwargs):
            super().__init__(*args, **kwargs)
            self.weight = FakeParameter()
            self.bias = FakeParameter()

    class FakeSequential(FakeModule):
        def __init__(self, *children):
            super().__init__()
            self.children = children

        def modules(self):
            yield self
            for child in self.children:
                yield from child.modules()

    class FakeBackbone(FakeModule):
        def __init__(self):
            super().__init__()
            self._parameters = {
                "encoder.weight": FakeParameter(),
                "blocks.0.attn.qkv.lora_A": FakeParameter(),
            }
            self.loaded = []

        def parameters(self):
            return iter(self._parameters.values())

        def named_parameters(self):
            return iter(self._parameters.items())

        def load_state_dict(self, state, strict=False):
            self.loaded.append((state, strict))

    nn_stub = types.ModuleType("torch.nn")
    nn_stub.Module = FakeModule
    nn_stub.Conv2d = FakeConv2d
    nn_stub.BatchNorm2d = FakeBatchNorm2d
    nn_stub.ReLU = FakeModule
    nn_stub.Sequential = FakeSequential
    nn_stub.BCEWithLogitsLoss = FakeModule
    nn_stub.init = SimpleNamespace(
        kaiming_normal_=lambda *args, **kwargs: None,
        constant_=lambda *args, **kwargs: None,
    )
    functional_stub = types.ModuleType("torch.nn.functional")

    def fake_hub_load(repo_path, model_type, **kwargs):
        backbone = FakeBackbone()
        calls.hub.append(
            {
                "repo_path": repo_path,
                "model_type": model_type,
                "kwargs": dict(kwargs),
                "backbone": backbone,
            }
        )
        return backbone

    def fake_torch_load(path, **kwargs):
        path = Path(path).resolve()
        contents = path.read_bytes()
        state = {"configured_weight_bytes": contents}
        calls.loads.append(
            {
                "path": path,
                "kwargs": dict(kwargs),
                "contents": contents,
                "state": state,
            }
        )
        return state

    torch_stub = types.ModuleType("torch")
    torch_stub.__path__ = []
    torch_stub.Tensor = type("Tensor", (), {})
    torch_stub.nn = nn_stub
    torch_stub.hub = SimpleNamespace(load=fake_hub_load)
    torch_stub.load = fake_torch_load

    peft_stub = types.ModuleType("peft")

    class FakeLoraConfig:
        def __init__(self, **kwargs):
            self.kwargs = kwargs

    peft_stub.LoraConfig = FakeLoraConfig
    peft_stub.inject_adapter_in_model = lambda config, backbone: backbone

    imdl_stub = types.ModuleType("IMDLBenCo")
    imdl_stub.__path__ = []
    registry_stub = types.ModuleType("IMDLBenCo.registry")
    registry_stub.MODELS = SimpleNamespace(
        register_module=lambda: (lambda cls: cls)
    )
    imdl_stub.registry = registry_stub

    modules = {
        "torch": torch_stub,
        "torch.nn": nn_stub,
        "torch.nn.functional": functional_stub,
        "peft": peft_stub,
        "IMDLBenCo": imdl_stub,
        "IMDLBenCo.registry": registry_stub,
    }
    return modules, calls


def _apply_load_model_patch_hunk(preimage: str) -> str:
    """Apply the checked-in load_model unified-diff hunk to a tiny fixture."""

    lines = IMDL_PATCH_PATH.read_text(encoding="utf-8").splitlines()
    start = next(
        index
        for index, line in enumerate(lines)
        if line.startswith("@@ ") and "def load_model(" in line
    )
    end = next(
        (
            index
            for index in range(start + 1, len(lines))
            if lines[index].startswith("@@ ") or lines[index].startswith("diff --git ")
        ),
        len(lines),
    )
    old_lines = []
    new_lines = []
    for line in lines[start + 1 : end]:
        if not line or line.startswith("\\ No newline"):
            continue
        if line[0] in {" ", "-"}:
            old_lines.append(line[1:])
        if line[0] in {" ", "+"}:
            new_lines.append(line[1:])
    old_block = "\n".join(old_lines)
    new_block = "\n".join(new_lines)
    if preimage.count(old_block) != 1:
        raise AssertionError("checked-in load_model patch no longer matches fixture")
    return preimage.replace(old_block, new_block, 1)


class LockedWeightLoadingTests(unittest.TestCase):
    def test_dinov2_and_dinov3_read_the_configured_file_not_hub_weights(self):
        cases = (
            (
                DINO3_MODEL_PATH,
                "DINOv3ForensicsLoRA",
                "dinov3_repo_path",
                "dinov3_weights_path",
                "dinov3_model_type",
                "dinov3_vitl16",
            ),
            (
                DINO2_MODEL_PATH,
                "DINOv2ForensicsLoRA",
                "dinov2_repo_path",
                "dinov2_weights_path",
                "dinov2_model_type",
                "dinov2_vitl14",
            ),
        )
        with tempfile.TemporaryDirectory() as tempdir:
            root = Path(tempdir).resolve()
            hub_repo = root / "pinned-upstream-repo"
            hub_repo.mkdir()
            for index, case in enumerate(cases):
                (
                    module_path,
                    class_name,
                    repo_argument,
                    weights_argument,
                    model_argument,
                    model_type,
                ) = case
                with self.subTest(model=class_name):
                    weight_contents = f"locked-{class_name}-{index}".encode()
                    configured_weights = root / f"configured-{index}.pth"
                    configured_weights.write_bytes(weight_contents)
                    modules, calls = _model_dependency_stubs()
                    model_module = _load_module(module_path, modules)
                    getattr(model_module, class_name)(
                        **{
                            repo_argument: str(hub_repo),
                            weights_argument: str(configured_weights),
                            model_argument: model_type,
                            "decoder_type": "linear",
                        }
                    )

                    self.assertEqual(len(calls.hub), 1)
                    hub_call = calls.hub[0]
                    self.assertEqual(hub_call["repo_path"], str(hub_repo))
                    self.assertEqual(hub_call["model_type"], model_type)
                    self.assertEqual(hub_call["kwargs"]["source"], "local")
                    self.assertIs(hub_call["kwargs"]["pretrained"], False)
                    self.assertNotIn("weights", hub_call["kwargs"])

                    self.assertEqual(len(calls.loads), 1)
                    load_call = calls.loads[0]
                    self.assertEqual(load_call["path"], configured_weights.resolve())
                    self.assertEqual(load_call["contents"], weight_contents)
                    self.assertEqual(load_call["kwargs"]["map_location"], "cpu")
                    self.assertIs(load_call["kwargs"]["weights_only"], True)
                    self.assertEqual(
                        hub_call["backbone"].loaded,
                        [(load_call["state"], True)],
                    )


class IMDLResumePatchTests(unittest.TestCase):
    def test_namespace_checkpoint_full_load_and_state_restoration(self):
        upstream_fixture = """\
def load_model(args, model_without_ddp, optimizer, loss_scaler):
    if args.resume:
        if args.resume.startswith('https'):
            checkpoint = torch.hub.load_state_dict_from_url(
                args.resume, map_location='cpu', check_hash=True)
        else:
            checkpoint = torch.load(args.resume, map_location='cpu')
        model_without_ddp.load_state_dict(checkpoint['model'])
        print("Resume checkpoint %s" % args.resume)
        if 'optimizer' in checkpoint and 'epoch' in checkpoint and not (hasattr(args, 'eval') and args.eval):
            optimizer.load_state_dict(checkpoint['optimizer'])
            args.start_epoch = checkpoint['epoch'] + 1
            if 'scaler' in checkpoint:
                loss_scaler.load_state_dict(checkpoint['scaler'])
            print("With optim & sched!")
"""
        patched_source = _apply_load_model_patch_hunk(upstream_fixture)
        tree = ast.parse(patched_source, filename="patched_misc_fixture.py")
        load_model_node = next(
            node
            for node in tree.body
            if isinstance(node, ast.FunctionDef) and node.name == "load_model"
        )

        load_calls = []

        def trusted_load(path, **kwargs):
            load_calls.append((Path(path).resolve(), dict(kwargs)))
            if kwargs.get("weights_only") is not False:
                raise pickle.UnpicklingError(
                    "argparse.Namespace is rejected by weights-only loading"
                )
            with Path(path).open("rb") as stream:
                return pickle.load(stream)

        namespace = {"torch": SimpleNamespace(load=trusted_load)}
        extracted = ast.Module(body=[load_model_node], type_ignores=[])
        ast.fix_missing_locations(extracted)
        exec(compile(extracted, "patched_misc_fixture.py", "exec"), namespace)

        class StateSink:
            def __init__(self):
                self.loaded = []

            def load_state_dict(self, state):
                self.loaded.append(state)

        checkpoint = {
            "model": {"encoder.weight": 11},
            "optimizer": {"step": 73},
            "epoch": 7,
            "scaler": {"scale": 4096.0},
            "args": argparse.Namespace(experiment="namespace-round-trip"),
            "dinoiml_best_evaluate_metric_value": 0.8125,
        }
        with tempfile.TemporaryDirectory() as tempdir:
            checkpoint_path = Path(tempdir).resolve() / "checkpoint-latest.pth"
            with checkpoint_path.open("wb") as stream:
                pickle.dump(checkpoint, stream)
            args = argparse.Namespace(resume=str(checkpoint_path), start_epoch=0)
            model = StateSink()
            optimizer = StateSink()
            scaler = StateSink()
            with contextlib.redirect_stdout(io.StringIO()):
                namespace["load_model"](args, model, optimizer, scaler)

            self.assertEqual(
                load_calls,
                [
                    (
                        checkpoint_path.resolve(),
                        {"map_location": "cpu", "weights_only": False},
                    )
                ],
            )
        self.assertEqual(model.loaded, [checkpoint["model"]])
        self.assertEqual(optimizer.loaded, [checkpoint["optimizer"]])
        self.assertEqual(scaler.loaded, [checkpoint["scaler"]])
        self.assertEqual(args.start_epoch, 8)
        self.assertEqual(args.dinoiml_best_evaluate_metric_value, 0.8125)
        self.assertIsInstance(checkpoint["args"], argparse.Namespace)

    def test_patch_logs_every_target_metric_and_the_selection_mean(self):
        patch = IMDL_PATCH_PATH.read_text(encoding="utf-8")
        self.assertIn("flattened_test_metrics = {", patch)
        self.assertIn("for dataset_name, dataset_metrics in values.items()", patch)
        self.assertIn("'test_selection_mean': float(evaluate_metric_value)", patch)
        self.assertIn("f.flush()", patch)
        self.assertIn("os.fsync(f.fileno())", patch)


class TrainingLauncherIsolationTests(unittest.TestCase):
    def test_torchrun_argv_routes_tensorboard_into_the_run_directory(self):
        launcher_text = TRAIN_LAUNCHER_PATH.read_text(encoding="utf-8")
        self.assertIn('--log_dir "$OUTPUT_DIR"', launcher_text)

        with tempfile.TemporaryDirectory() as tempdir:
            root = Path(tempdir).resolve()
            output = root / "run-output"
            config = root / "experiment.yaml"
            config.write_text("model: StubModel\n", encoding="utf-8")
            argv_trace = root / "torchrun-argv.txt"

            python_stub = root / "python-stub.sh"
            python_stub.write_text(
                """#!/usr/bin/env bash
set -euo pipefail
case "${*: -1}" in
  model)
    printf '%s\n' 'StubModel'
    ;;
  --cli-lines)
    printf '%s\n' '--model' 'StubModel' '--batch_size' '24'
    ;;
  *)
    printf '%s\n' '{"model":"StubModel","batch_size":24}'
    ;;
esac
""",
                encoding="utf-8",
            )
            python_stub.chmod(0o755)

            torchrun_stub = root / "torchrun-stub.sh"
            torchrun_stub.write_text(
                """#!/usr/bin/env bash
set -euo pipefail
printf '%s\n' "$@" > "$ARGV_TRACE"
""",
                encoding="utf-8",
            )
            torchrun_stub.chmod(0o755)

            environment = os.environ.copy()
            environment.update(
                {
                    "ARGV_TRACE": str(argv_trace),
                    "OUTPUT_DIR": str(output),
                    "PYTHON_BIN": str(python_stub),
                    "TORCHRUN_BIN": str(torchrun_stub),
                    "NPROC": "1",
                    "MASTER_PORT": "29599",
                }
            )
            result = subprocess.run(
                ["/bin/bash", str(TRAIN_LAUNCHER_PATH), str(config)],
                cwd=REPO_ROOT,
                env=environment,
                check=True,
                text=True,
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
            )

            self.assertTrue(
                argv_trace.is_file(),
                f"torchrun stub was not called:\n{result.stdout}\n{result.stderr}",
            )
            argv = argv_trace.read_text(encoding="utf-8").splitlines()
            self.assertEqual(argv.count("--log_dir"), 1)
            self.assertEqual(argv[argv.index("--log_dir") + 1], str(output))
            self.assertEqual(argv.count("--output_dir"), 1)
            self.assertEqual(argv[argv.index("--output_dir") + 1], str(output))
            self.assertNotIn("./output_dir", argv)


if __name__ == "__main__":
    unittest.main()
