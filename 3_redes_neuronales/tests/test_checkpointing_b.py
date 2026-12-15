"""Pruebas de carga segura de checkpoints de Ruta B."""

from __future__ import annotations

import copy
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

import torch
from torch.optim import AdamW

PARTE_3 = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PARTE_3))

from parte3.checkpointing import save_checkpoint_atomic
from parte3.checkpointing_b import load_route_b_model_checkpoint
from parte3.model import MLPClassifier, MLPConfig


class RouteBCheckpointTests(unittest.TestCase):
    def setUp(self) -> None:
        torch.manual_seed(23)
        self.model_config = MLPConfig(
            input_dim=384,
            num_classes=3,
            hidden_dims=(12, 6),
            activation="gelu",
            dropout=0.2,
        )
        self.model = MLPClassifier(self.model_config)
        self.optimizer = AdamW(self.model.parameters(), lr=1e-3)
        self.classes = ("101", "33", "72")
        self.config = {
            "route": "B",
            "representation": "frozen_minilm",
            "model": self.model_config.to_dict(),
            "minilm": {
                "encoder": "sentence-transformers/all-MiniLM-L6-v2",
                "pooling": "media con attention_mask",
                "max_length": 512,
                "length_policy": "truncar al final",
                "frozen": True,
            },
            "seed": 23,
        }

    def _save(
        self,
        path: Path,
        *,
        config: dict[str, object] | None = None,
        classes: tuple[str, ...] | None = None,
    ) -> None:
        save_checkpoint_atomic(
            path,
            self.model,
            self.optimizer,
            epoch=4,
            validation_macro_f1=0.73,
            classes=self.classes if classes is None else classes,
            config=self.config if config is None else config,
        )

    def test_reconstructs_exact_logits_and_preserves_metadata(self) -> None:
        features = torch.randn(5, 384)
        self.model.eval()
        with torch.inference_mode():
            expected_logits = self.model(features).clone()

        with tempfile.TemporaryDirectory() as temp_dir:
            checkpoint = Path(temp_dir) / "route_b.pt"
            self._save(checkpoint)
            with mock.patch("torch.load", wraps=torch.load) as safe_load:
                loaded = load_route_b_model_checkpoint(
                    checkpoint,
                    expected_classes=self.classes,
                )
            with torch.inference_mode():
                restored_logits = loaded.model(features)

        torch.testing.assert_close(restored_logits, expected_logits, rtol=0.0, atol=0.0)
        self.assertFalse(loaded.model.training)
        self.assertEqual(loaded.model.config, self.model_config)
        self.assertEqual(loaded.metadata.epoch, 4)
        self.assertEqual(loaded.metadata.validation_macro_f1, 0.73)
        self.assertEqual(loaded.metadata.classes, self.classes)
        self.assertEqual(loaded.metadata.config, self.config)
        self.assertTrue(safe_load.call_args.kwargs["weights_only"])

    def test_rejects_wrong_route_or_representation(self) -> None:
        invalid_values = (
            ("route", "A"),
            ("representation", "fixed_word2vec"),
        )
        with tempfile.TemporaryDirectory() as temp_dir:
            for index, (field, value) in enumerate(invalid_values):
                with self.subTest(field=field):
                    config = copy.deepcopy(self.config)
                    config[field] = value
                    checkpoint = Path(temp_dir) / f"invalid_{index}.pt"
                    self._save(checkpoint, config=config)
                    with self.assertRaises(ValueError):
                        load_route_b_model_checkpoint(checkpoint)

    def test_rejects_input_dimension_other_than_384(self) -> None:
        config = copy.deepcopy(self.config)
        model_config = dict(config["model"])
        model_config["input_dim"] = 383
        config["model"] = model_config

        with tempfile.TemporaryDirectory() as temp_dir:
            checkpoint = Path(temp_dir) / "wrong_dimension.pt"
            self._save(checkpoint, config=config)
            with self.assertRaisesRegex(ValueError, "384"):
                load_route_b_model_checkpoint(checkpoint)

    def test_rejects_invalid_minilm_contract(self) -> None:
        invalid_contracts = []
        for missing_field in (
            "encoder",
            "pooling",
            "max_length",
            "length_policy",
        ):
            contract = copy.deepcopy(self.config["minilm"])
            del contract[missing_field]
            invalid_contracts.append(contract)
        not_frozen = copy.deepcopy(self.config["minilm"])
        not_frozen["frozen"] = False
        invalid_contracts.append(not_frozen)

        with tempfile.TemporaryDirectory() as temp_dir:
            for index, contract in enumerate(invalid_contracts):
                with self.subTest(contract=contract):
                    config = copy.deepcopy(self.config)
                    config["minilm"] = contract
                    checkpoint = Path(temp_dir) / f"contract_{index}.pt"
                    self._save(checkpoint, config=config)
                    with self.assertRaises(ValueError):
                        load_route_b_model_checkpoint(checkpoint)

    def test_rejects_invalid_or_mismatched_classes(self) -> None:
        with tempfile.TemporaryDirectory() as temp_dir:
            invalid_checkpoint = Path(temp_dir) / "invalid_classes.pt"
            self._save(invalid_checkpoint, classes=("", "33", "72"))
            with self.assertRaises(ValueError):
                load_route_b_model_checkpoint(invalid_checkpoint)

            mismatch_checkpoint = Path(temp_dir) / "class_count.pt"
            self._save(mismatch_checkpoint, classes=("101", "33"))
            with self.assertRaisesRegex(ValueError, "mapa de clases"):
                load_route_b_model_checkpoint(mismatch_checkpoint)

            valid_checkpoint = Path(temp_dir) / "expected_order.pt"
            self._save(valid_checkpoint)
            with self.assertRaisesRegex(ValueError, "orden de clases"):
                load_route_b_model_checkpoint(
                    valid_checkpoint,
                    expected_classes=("33", "101", "72"),
                )

    def test_rejects_invalid_mlp_configuration(self) -> None:
        config = copy.deepcopy(self.config)
        model_config = dict(config["model"])
        model_config["hidden_dims"] = ()
        config["model"] = model_config

        with tempfile.TemporaryDirectory() as temp_dir:
            checkpoint = Path(temp_dir) / "invalid_mlp.pt"
            self._save(checkpoint, config=config)
            with self.assertRaisesRegex(ValueError, "MLP"):
                load_route_b_model_checkpoint(checkpoint)


if __name__ == "__main__":
    unittest.main()
