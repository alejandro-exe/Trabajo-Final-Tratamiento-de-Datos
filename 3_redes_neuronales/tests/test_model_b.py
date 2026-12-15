
"""Pruebas de la MLP compartida sobre embeddings MiniLM de la Ruta B."""

from __future__ import annotations

import sys
import unittest
from pathlib import Path

import torch
from torch import nn

PARTE_3 = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PARTE_3))

from parte3.data import ClassMapping
from parte3.data_b import MiniLMInputMetadata, RouteBData
from parte3.model import MLPClassifier, MLPConfig
from parte3.model_b import build_route_b_mlp


def make_data(num_classes: int = 39) -> RouteBData:
    classes = tuple(str(index) for index in range(num_classes))
    return RouteBData(
        classes=ClassMapping(level=2, classes=classes),
        splits={},
        input_dim=384,
        input_metadata=MiniLMInputMetadata(
            encoder="sentence-transformers/all-MiniLM-L6-v2",
            pooling="media con attention_mask",
            max_length=512,
            length_policy="truncar al final",
            frozen=True,
        ),
    )


class RouteBMLPTests(unittest.TestCase):
    def test_one_hidden_layer_produces_39_logits(self) -> None:
        model = build_route_b_mlp(
            make_data(num_classes=39),
            hidden_dims=(128,),
            dropout=0.0,
        )

        logits = model(torch.randn(16, 384))

        self.assertEqual(logits.shape, (16, 39))
        self.assertEqual(model.config.input_dim, 384)
        self.assertEqual(model.config.num_classes, 39)
        self.assertEqual(model.num_parameters, 54_311)

    def test_two_hidden_layers_produce_6_logits(self) -> None:
        model = build_route_b_mlp(
            make_data(num_classes=6),
            hidden_dims=(64, 32),
            activation="gelu",
            dropout=0.2,
        )

        logits = model(torch.randn(8, 384))

        self.assertEqual(logits.shape, (8, 6))
        self.assertTrue(any(isinstance(layer, nn.GELU) for layer in model.network))
        self.assertEqual(
            sum(isinstance(layer, nn.Dropout) for layer in model.network),
            2,
        )

    def test_builder_reuses_shared_model_types(self) -> None:
        model = build_route_b_mlp(make_data())

        self.assertIsInstance(model, MLPClassifier)
        self.assertIsInstance(model.config, MLPConfig)
        self.assertFalse(any(isinstance(layer, nn.Softmax) for layer in model.modules()))
        self.assertIsInstance(model.network[-1], nn.Linear)

    def test_eval_mode_disables_dropout(self) -> None:
        torch.manual_seed(42)
        model = build_route_b_mlp(make_data(), dropout=0.8)
        features = torch.randn(64, 384)
        dropout_layers = [
            layer for layer in model.modules() if isinstance(layer, nn.Dropout)
        ]

        model.train()
        train_first = model(features)
        train_second = model(features)
        self.assertTrue(all(layer.training for layer in dropout_layers))
        self.assertFalse(torch.equal(train_first, train_second))

        model.eval()
        with torch.no_grad():
            validation_first = model(features)
            validation_second = model(features)
        self.assertTrue(all(not layer.training for layer in dropout_layers))
        self.assertTrue(torch.equal(validation_first, validation_second))

    def test_invalid_architectures_are_rejected(self) -> None:
        invalid_hidden_dims = ((), (64, 32, 16), (0,))
        for hidden_dims in invalid_hidden_dims:
            with self.subTest(hidden_dims=hidden_dims), self.assertRaises(ValueError):
                build_route_b_mlp(make_data(), hidden_dims=hidden_dims)

        with self.assertRaisesRegex(ValueError, "dropout"):
            build_route_b_mlp(make_data(), dropout=1.0)

    def test_forward_rejects_wrong_minilm_shape(self) -> None:
        model = build_route_b_mlp(make_data())

        with self.assertRaisesRegex(ValueError, "bidimensional"):
            model(torch.randn(384))
        with self.assertRaisesRegex(ValueError, "Dimensión de entrada"):
            model(torch.randn(4, 383))

    @unittest.skipUnless(torch.cuda.is_available(), "CUDA no está disponible")
    def test_forward_runs_on_cuda(self) -> None:
        model = build_route_b_mlp(make_data()).to("cuda")
        features = torch.randn(32, 384, device="cuda")

        with torch.no_grad():
            logits = model(features)
        torch.cuda.synchronize()

        self.assertEqual(next(model.parameters()).device.type, "cuda")
        self.assertEqual(logits.device.type, "cuda")
        self.assertEqual(logits.shape, (32, 39))


if __name__ == "__main__":
    unittest.main()
