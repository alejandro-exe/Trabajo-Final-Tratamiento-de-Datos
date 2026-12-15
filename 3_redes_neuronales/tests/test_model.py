# ruff: noqa: I001
"""Pruebas de construcción y forward de la MLP configurable."""

from __future__ import annotations

import sys
import unittest
from pathlib import Path

import torch
from torch import nn


PARTE_3 = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PARTE_3))

from parte3.data import ClassMapping, RouteAData, TrainScalingStats
from parte3.model import MLPClassifier, MLPConfig, build_route_a_mlp


def make_data(input_dim: int = 100, num_classes: int = 39) -> RouteAData:
    classes = tuple(str(index) for index in range(num_classes))
    return RouteAData(
        classes=ClassMapping(level=2, classes=classes),
        splits={},
        input_dim=input_dim,
        train_scaling=TrainScalingStats(0.0, 1.0, 1.0, 0.0),
    )


class MLPClassifierTests(unittest.TestCase):
    def test_one_hidden_layer_produces_one_logit_per_class(self) -> None:
        model = MLPClassifier(
            MLPConfig(
                input_dim=100,
                num_classes=39,
                hidden_dims=(128,),
                dropout=0.0,
            )
        )
        logits = model(torch.randn(16, 100))

        # Cada proyecto debe producir exactamente un valor por clase de nivel 2.
        self.assertEqual(logits.shape, (16, 39))
        # La arquitectura 100→128→39 tiene un número de parámetros conocido.
        self.assertEqual(model.num_parameters, 17_959)

    def test_two_hidden_layers_and_activation_are_configurable(self) -> None:
        model = MLPClassifier(
            MLPConfig(
                input_dim=100,
                num_classes=6,
                hidden_dims=(64, 32),
                activation="gelu",
                dropout=0.2,
            )
        )
        logits = model(torch.randn(8, 100))

        # Dos capas ocultas deben conservar batch y cambiar solo la salida a 6 clases.
        self.assertEqual(logits.shape, (8, 6))
        # La activación solicitada debe formar parte de la red construida.
        self.assertTrue(any(isinstance(layer, nn.GELU) for layer in model.network))
        # Dropout debe insertarse después de cada una de las capas ocultas.
        self.assertEqual(
            sum(isinstance(layer, nn.Dropout) for layer in model.network),
            2,
        )

    def test_builder_infers_input_and_output_dimensions(self) -> None:
        model = build_route_a_mlp(make_data(input_dim=384, num_classes=6))

        # La dimensión de entrada debe proceder de la representación cargada.
        self.assertEqual(model.config.input_dim, 384)
        # La salida debe inferirse del número de clases del objetivo seleccionado.
        self.assertEqual(model.config.num_classes, 6)

    def test_network_has_no_softmax_layer(self) -> None:
        model = build_route_a_mlp(make_data(), dropout=0.0)

        # CrossEntropyLoss necesita logits crudos, no probabilidades normalizadas.
        self.assertFalse(any(isinstance(layer, nn.Softmax) for layer in model.modules()))
        self.assertIsInstance(model.network[-1], nn.Linear)

    def test_eval_mode_disables_dropout(self) -> None:
        torch.manual_seed(42)
        model = build_route_a_mlp(make_data(), dropout=0.8)
        features = torch.randn(64, 100)
        dropout_layers = [
            layer for layer in model.modules() if isinstance(layer, nn.Dropout)
        ]

        model.train()
        train_first = model(features)
        train_second = model(features)
        # En train, dropout permanece activo y puede cambiar dos forwards iguales.
        self.assertTrue(all(layer.training for layer in dropout_layers))
        self.assertFalse(torch.equal(train_first, train_second))

        model.eval()
        with torch.no_grad():
            validation_first = model(features)
            validation_second = model(features)
        # En validation/test, eval desactiva todas las capas de dropout.
        self.assertTrue(all(not layer.training for layer in dropout_layers))
        self.assertTrue(torch.equal(validation_first, validation_second))

    def test_invalid_architectures_are_rejected(self) -> None:
        invalid_hidden_dims = ((), (64, 32, 16), (0,))
        for hidden_dims in invalid_hidden_dims:
            # Solo se permiten una o dos capas ocultas con tamaños positivos.
            with self.subTest(hidden_dims=hidden_dims), self.assertRaises(ValueError):
                MLPConfig(100, 39, hidden_dims=hidden_dims)

        # Dropout igual a uno eliminaría toda la señal de la capa.
        with self.assertRaisesRegex(ValueError, "dropout"):
            MLPConfig(100, 39, dropout=1.0)

    def test_forward_rejects_wrong_feature_shape(self) -> None:
        model = build_route_a_mlp(make_data())

        # Un vector aislado carece de la dimensión de batch requerida.
        with self.assertRaisesRegex(ValueError, "bidimensional"):
            model(torch.randn(100))
        # Una representación distinta no puede entrar en una MLP de 100 features.
        with self.assertRaisesRegex(ValueError, "Dimensión de entrada"):
            model(torch.randn(4, 99))

    @unittest.skipUnless(torch.cuda.is_available(), "CUDA no está disponible")
    def test_forward_runs_on_cuda(self) -> None:
        model = build_route_a_mlp(make_data()).to("cuda")
        features = torch.randn(32, 100, device="cuda")

        with torch.no_grad():
            logits = model(features)
        torch.cuda.synchronize()

        # Tanto el modelo como sus logits deben permanecer en la RTX durante forward.
        self.assertEqual(next(model.parameters()).device.type, "cuda")
        self.assertEqual(logits.device.type, "cuda")
        self.assertEqual(logits.shape, (32, 39))


if __name__ == "__main__":
    unittest.main()
