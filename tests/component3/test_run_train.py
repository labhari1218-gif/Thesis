"""Tests for Component 3 training orchestration helpers."""

from __future__ import annotations

import importlib.util
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

try:
    import torch
    from torch import nn
    from torch.utils.data import DataLoader, Dataset
except ModuleNotFoundError:  # pragma: no cover - environment-dependent
    torch = None  # type: ignore[assignment]
    nn = None  # type: ignore[assignment]
    DataLoader = None  # type: ignore[assignment]
    Dataset = object  # type: ignore[assignment]


def _load_run_train_module():
    repo_root = Path(__file__).resolve().parents[2]
    module_path = repo_root / "src" / "component3" / "run_train.py"
    spec = importlib.util.spec_from_file_location("component3_run_train_test", module_path)
    module = importlib.util.module_from_spec(spec)
    assert spec.loader is not None
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


class _FakeParam:
    def __init__(self) -> None:
        self.requires_grad = True


class _FakeModel:
    def __init__(self) -> None:
        self.params = {
            "base_model.bert.base_model.encoder.layer0.weight": _FakeParam(),
            "base_model.bert.base_model.pooler.weight": _FakeParam(),
            "base_model.classifier.weight": _FakeParam(),
        }

    def named_parameters(self):
        return self.params.items()


class _LabelDataset(Dataset):
    def __init__(self, labels):
        self.labels = list(labels)

    def __len__(self):
        return len(self.labels)

    def __getitem__(self, idx):
        return int(self.labels[idx])


if torch is not None and nn is not None:
    class _TinyBaseModel(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.name = "tiny_base"
            self.gnn_out_features = 4

            self.bert = nn.Module()
            self.bert.base_model = nn.Module()
            self.bert.base_model.encoder = nn.Linear(4, 4)
            self.bert.base_model.pooler = nn.Linear(4, 4)

            self.classifier = nn.Linear(4, 1)

            self.latest_x_sup = None
            self.latest_x_ref = None
            self.latest_edge_index = None

        def forward(self, claim_tokens, data_graph):
            batch_size = int(claim_tokens["input_ids"].shape[0])
            x = data_graph.x
            if x.size(1) < self.gnn_out_features:
                pad = torch.zeros((x.size(0), self.gnn_out_features - x.size(1)), dtype=x.dtype)
                x = torch.cat((x, pad), dim=1)
            x = x[:, : self.gnn_out_features]

            self.latest_x_sup = x
            self.latest_x_ref = x
            self.latest_edge_index = data_graph.edge_index
            return torch.zeros((batch_size,), dtype=torch.float32)


@unittest.skipUnless(torch is not None and DataLoader is not None, "torch deps unavailable")
class RunTrainHelperTests(unittest.TestCase):
    def test_default_stage_plan_matches_locked_schedule(self) -> None:
        mod = _load_run_train_module()
        cfg = mod.Component3TrainConfig()
        stages = mod.build_stage_plan(cfg)

        self.assertEqual(len(stages), 2)
        self.assertEqual(stages[0].name, "stage1_freeze_bert")
        self.assertEqual(stages[0].epochs, 5)
        self.assertAlmostEqual(stages[0].learning_rate, 1.0e-5, places=12)
        self.assertFalse(stages[0].unfreeze_pooler)

        self.assertEqual(stages[1].name, "stage2_unfreeze_pooler")
        self.assertEqual(stages[1].epochs, 5)
        self.assertAlmostEqual(stages[1].learning_rate, 2.0e-6, places=12)
        self.assertTrue(stages[1].unfreeze_pooler)

    def test_config_to_dict_contains_multitask_and_resource_defaults(self) -> None:
        mod = _load_run_train_module()
        payload = mod.config_to_dict(mod.Component3TrainConfig())

        self.assertEqual(payload["task"], "T3.3")
        self.assertEqual(payload["batch_size"], 8)
        self.assertEqual(payload["max_seq_len"], 256)
        self.assertEqual(payload["train_subset_size"], 0)
        self.assertEqual(payload["val_subset_size"], 0)
        self.assertEqual(payload["subset_sampling"], "stratified")
        self.assertEqual(payload["loss"]["lambda_evidence"], 0.1)
        self.assertEqual(len(payload["stages"]), 2)

    def test_write_config_yaml_persists_expected_keys(self) -> None:
        mod = _load_run_train_module()
        payload = mod.config_to_dict(mod.Component3TrainConfig())

        with tempfile.TemporaryDirectory() as tmp_dir:
            path = Path(tmp_dir) / "config.yaml"
            mod.write_config_yaml(path, payload)
            self.assertTrue(path.exists())
            text = path.read_text(encoding="utf-8")
            self.assertIn("task:", text)
            self.assertIn("pipeline:", text)
            self.assertIn("lambda_evidence:", text)
            self.assertIn("stages:", text)

    def test_configure_trainable_parameters_applies_stage_rules(self) -> None:
        mod = _load_run_train_module()
        model = _FakeModel()

        mod.configure_trainable_parameters(model, unfreeze_pooler=False)
        self.assertFalse(model.params["base_model.bert.base_model.encoder.layer0.weight"].requires_grad)
        self.assertFalse(model.params["base_model.bert.base_model.pooler.weight"].requires_grad)
        self.assertTrue(model.params["base_model.classifier.weight"].requires_grad)

        mod.configure_trainable_parameters(model, unfreeze_pooler=True)
        self.assertFalse(model.params["base_model.bert.base_model.encoder.layer0.weight"].requires_grad)
        self.assertTrue(model.params["base_model.bert.base_model.pooler.weight"].requires_grad)
        self.assertTrue(model.params["base_model.classifier.weight"].requires_grad)

    def test_subset_size_zero_keeps_full_loader(self) -> None:
        mod = _load_run_train_module()
        dataset = _LabelDataset([0, 1, 0, 1, 0, 1])
        loader = DataLoader(dataset, batch_size=2, shuffle=False)

        out_train = mod._subset_dataloader(loader, max_samples=0, subset_sampling="stratified", seed=123)
        out_val = mod._subset_dataloader(loader, max_samples=0, subset_sampling="prefix", seed=123)

        self.assertIs(out_train, loader)
        self.assertIs(out_val, loader)

    def test_stratified_subsetting_preserves_label_mix_and_is_deterministic(self) -> None:
        mod = _load_run_train_module()
        labels = ([0] * 80) + ([1] * 20)
        loader = DataLoader(_LabelDataset(labels), batch_size=8, shuffle=False)

        subset_loader_a = mod._subset_dataloader(loader, max_samples=30, subset_sampling="stratified", seed=57)
        subset_loader_b = mod._subset_dataloader(loader, max_samples=30, subset_sampling="stratified", seed=57)

        idx_a = list(subset_loader_a.dataset.indices)
        idx_b = list(subset_loader_b.dataset.indices)
        self.assertEqual(idx_a, idx_b)

        subset_labels = [labels[i] for i in idx_a]
        full_pos_rate = sum(labels) / len(labels)
        subset_pos_rate = sum(subset_labels) / len(subset_labels)

        self.assertAlmostEqual(subset_pos_rate, full_pos_rate, delta=0.10)

    def test_optimizer_state_is_preserved_across_stages(self) -> None:
        mod = _load_run_train_module()

        class _DummyDataset(Dataset):
            def __init__(self, n: int):
                self.labels = [0] * n
                self.n = n

            def __len__(self):
                return self.n

            def __getitem__(self, idx):
                return idx

        loader = DataLoader(_DummyDataset(4), batch_size=2, shuffle=False)

        optimizer_ids = []
        state_call_counts = []

        def _fake_train(model, criterion, optimizer, qa_gnn, train_loader, val_loader=None, n_epochs=1,
                        scheduler=None, grad_accum_steps=1, n_early_stop=None, save_models=True,
                        device=None, non_blocking=False, verbose=0):
            optimizer_ids.append(id(optimizer))
            first_param = optimizer.param_groups[0]["params"][0]
            state = optimizer.state.setdefault(first_param, {})
            state["calls"] = int(state.get("calls", 0)) + 1
            state_call_counts.append(int(state["calls"]))
            history = {
                "best_epoch": 1,
                "best_val_loss": 0.1,
                "best_val_accuracy": 60.0,
                "model_name": "dummy",
            }
            return history, {"best_model_state_dict": model.state_dict()}

        fake_metrics = {
            "overall": {
                "accuracy": 0.60,
                "precision": 0.57,
                "recall": 0.80,
                "f1": 0.67,
            }
        }

        cfg = mod.Component3TrainConfig(
            run_id="unit_test_optimizer_persist",
            output_root=tempfile.gettempdir(),
            train_subset_size=0,
            val_subset_size=0,
            stage1_epochs=1,
            stage2_epochs=1,
            evaluate_after_training=True,
            gradient_accumulation_steps=2,
            enforce_no_collapse_gate=False,
        )

        with patch("train.train", side_effect=_fake_train), patch(
            "evaluate.evaluate_on_test_set", return_value=fake_metrics
        ):
            _run_dir, results = mod.run_training(
                cfg,
                model=_TinyBaseModel(),
                train_loader=loader,
                val_loader=loader,
                test_loader=loader,
            )

        self.assertEqual(len(optimizer_ids), 2)
        self.assertEqual(len(set(optimizer_ids)), 1)
        self.assertEqual(state_call_counts, [1, 2])
        self.assertEqual(results["stages"][0]["optimizer_id"], results["stages"][1]["optimizer_id"])


if __name__ == "__main__":
    unittest.main()
