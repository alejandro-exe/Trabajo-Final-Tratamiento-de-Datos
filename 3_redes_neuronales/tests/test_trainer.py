"""Pruebas del bucle de entrenamiento y conexión con TensorBoard."""

from __future__ import annotations

import random
import sys
import tempfile
import unittest
from datetime import UTC, datetime
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.optim import AdamW
from torch.utils.data import DataLoader

PARTE_3 = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PARTE_3))

from parte3.checkpointing import load_route_a_model_checkpoint
from parte3.data import SplitData
from parte3.loaders import VectorClassificationDataset
from parte3.model import MLPClassifier, MLPConfig
from parte3.trainer import (
    BestCheckpointConfig,
    TrainingConfig,
    build_route_a_run_id,
    parse_route_a_run_id,
    resolve_device,
    seed_everything,
    train_classifier,
)


def make_split(name: str, repeats: int) -> SplitData:
    base_features = np.asarray(
        [[2.0, 0.0], [0.0, 2.0], [-2.0, -2.0]],
        dtype=np.float32,
    )
    features = np.tile(base_features, (repeats, 1))
    labels = np.tile(np.arange(3, dtype=np.int64), repeats)
    codes = np.asarray([("A", "B", "C")[label] for label in labels], dtype=str)
    size = len(labels)
    return SplitData(
        name=name,  # type: ignore[arg-type]
        project_ids=np.asarray([f"{name}-{index}" for index in range(size)], dtype=str),
        level1_codes=np.full(size, "L1", dtype=str),
        level2_codes=codes,
        label_codes=codes,
        label_indices=labels,
        features=features,
    )


def make_loaders() -> tuple[DataLoader, DataLoader]:
    generator = torch.Generator().manual_seed(42)
    train_loader = DataLoader(
        VectorClassificationDataset(make_split("train", repeats=4)),
        batch_size=4,
        shuffle=True,
        generator=generator,
    )
    validation_loader = DataLoader(
        VectorClassificationDataset(make_split("validation", repeats=2)),
        batch_size=3,
        shuffle=False,
    )
    return train_loader, validation_loader


def make_model_and_optimizer() -> tuple[MLPClassifier, AdamW]:
    model = MLPClassifier(
        MLPConfig(
            input_dim=2,
            num_classes=3,
            hidden_dims=(6,),
            dropout=0.1,
        )
    )
    return model, AdamW(model.parameters(), lr=1e-2)


class TrainerTests(unittest.TestCase):
    def test_builds_unique_run_id_from_edited_configuration(self) -> None:
        run_id = build_route_a_run_id(
            level=2,
            hidden_dims=(256, 128),
            activation="gelu",
            dropout=0.15,
            class_weighting="balanced",
            optimizer_name="adamw",
            learning_rate=3e-4,
            weight_decay=1e-3,
            batch_size=128,
            epochs=40,
            seed=42,
            timestamp=datetime(2026, 11, 15, 12, 34, 56, tzinfo=UTC),
        )

        # El nombre debe reflejar la configuración y evitar colisiones entre runs.
        self.assertEqual(
            run_id,
            "ra-l2-h256x128-gelu-d0p15-cwbalanced-optadamw-"
            "lr0p0003-wd0p001-bs128-e40-s42-20261115T123456Z",
        )

    def test_parses_every_field_from_generated_run_id(self) -> None:
        timestamp = datetime(2026, 11, 15, 12, 34, 56, tzinfo=UTC)
        run_id = build_route_a_run_id(
            level=2,
            hidden_dims=(256, 128),
            activation="leaky_relu",
            dropout=0.15,
            class_weighting="balanced",
            optimizer_name="adamw",
            learning_rate=3e-4,
            weight_decay=1e-3,
            batch_size=128,
            epochs=40,
            seed=42,
            timestamp=timestamp,
        )

        parsed = parse_route_a_run_id(run_id)

        # Todos los hiperparámetros deben poder recuperarse sin archivos auxiliares.
        self.assertEqual(parsed.level, 2)
        self.assertEqual(parsed.hidden_dims, (256, 128))
        self.assertEqual(parsed.activation, "leaky_relu")
        self.assertEqual(parsed.dropout, 0.15)
        self.assertEqual(parsed.class_weighting, "balanced")
        self.assertEqual(parsed.optimizer_name, "adamw")
        self.assertEqual(parsed.learning_rate, 3e-4)
        self.assertEqual(parsed.weight_decay, 1e-3)
        self.assertEqual(parsed.batch_size, 128)
        self.assertEqual(parsed.epochs, 40)
        self.assertEqual(parsed.seed, 42)
        self.assertEqual(parsed.timestamp, timestamp)

    def test_reduced_training_updates_model_and_exports_history(self) -> None:
        torch.manual_seed(3)
        model, optimizer = make_model_and_optimizer()
        initial_parameters = [parameter.detach().clone() for parameter in model.parameters()]
        train_loader, validation_loader = make_loaders()

        with tempfile.TemporaryDirectory() as temp_dir:
            output_dir = Path(temp_dir) / "runs"
            result = train_classifier(
                model=model,
                train_loader=train_loader,
                validation_loader=validation_loader,
                loss_function=nn.CrossEntropyLoss(),
                optimizer=optimizer,
                config=TrainingConfig(
                    epochs=2,
                    run_id="reduced-cpu",
                    output_dir=output_dir,
                    device="cpu",
                    tensorboard_enabled=False,
                ),
            )

            # Historial y curvas deben quedar dentro del directorio del run.
            self.assertTrue(all(path.is_file() for path in result.history_paths.values()))
            self.assertEqual(result.run_dir, output_dir / "reduced-cpu")
            # Desactivar TensorBoard no debe crear un directorio de eventos.
            self.assertIsNone(result.tensorboard_dir)
            self.assertFalse((result.run_dir / "tensorboard_disabled").exists())

        # Dos épocas deben producir dos métricas y dos tiempos válidos.
        self.assertEqual(len(result.history.records), 2)
        self.assertEqual(len(result.epoch_seconds), 2)
        self.assertTrue(all(seconds >= 0 for seconds in result.epoch_seconds))
        self.assertGreaterEqual(result.total_seconds, sum(result.epoch_seconds))
        # Forward/backward/step deben modificar al menos un parámetro.
        self.assertTrue(
            any(
                not torch.equal(before, after)
                for before, after in zip(
                    initial_parameters,
                    model.parameters(),
                    strict=True,
                )
            )
        )
        # La última operación debe ser validation en modo eval y sin memoria CUDA.
        self.assertFalse(model.training)
        self.assertEqual(result.device.type, "cpu")
        self.assertIsNone(result.max_cuda_memory_bytes)
        self.assertEqual(result.final_validation.num_examples, 6)

    def test_saves_best_checkpoint_without_stopping_training(self) -> None:
        model, optimizer = make_model_and_optimizer()
        train_loader, validation_loader = make_loaders()

        with tempfile.TemporaryDirectory() as temp_dir:
            root = Path(temp_dir)
            checkpoint_path = root / "checkpoints" / "best_model.pt"
            result = train_classifier(
                model=model,
                train_loader=train_loader,
                validation_loader=validation_loader,
                loss_function=nn.CrossEntropyLoss(),
                optimizer=optimizer,
                config=TrainingConfig(
                    epochs=3,
                    run_id="checkpointed-run",
                    output_dir=root / "runs",
                    device="cpu",
                    best_checkpoint=BestCheckpointConfig(
                        path=checkpoint_path,
                        classes=("A", "B", "C"),
                        metadata={
                            "route": "A",
                            "model": model.config.to_dict(),
                            "seed": 42,
                        },
                    ),
                ),
            )

            loaded = load_route_a_model_checkpoint(
                checkpoint_path,
                expected_classes=("A", "B", "C"),
            )
            best = max(
                result.history.records,
                key=lambda metrics: metrics.validation_macro_f1,
            )

            self.assertEqual(len(result.history.records), 3)
            self.assertEqual(result.best_checkpoint_path, checkpoint_path)
            self.assertEqual(result.best_epoch, best.epoch)
            self.assertEqual(result.best_validation_macro_f1, best.validation_macro_f1)
            self.assertEqual(loaded.metadata.epoch, best.epoch)
            self.assertEqual(loaded.metadata.validation_macro_f1, best.validation_macro_f1)

    def test_tensorboard_flag_writes_events_in_run_directory(self) -> None:
        model, optimizer = make_model_and_optimizer()
        train_loader, validation_loader = make_loaders()

        with tempfile.TemporaryDirectory() as temp_dir:
            root = Path(temp_dir)
            result = train_classifier(
                model=model,
                train_loader=train_loader,
                validation_loader=validation_loader,
                loss_function=nn.CrossEntropyLoss(),
                optimizer=optimizer,
                config=TrainingConfig(
                    epochs=1,
                    run_id="with-tensorboard",
                    output_dir=root / "runs",
                    device="cpu",
                    tensorboard_enabled=True,
                    tensorboard_log_dir=root / "tensorboard",
                ),
            )

            tensorboard_dir = result.tensorboard_dir
            assert tensorboard_dir is not None
            events = list(tensorboard_dir.rglob("events.out.tfevents.*"))
            # El flag debe conectar el historial del bucle con SummaryWriter.
            self.assertTrue(events)
            self.assertEqual(
                result.tensorboard_dir,
                root / "tensorboard" / "with-tensorboard",
            )

    def test_short_storage_id_avoids_long_tensorboard_paths(self) -> None:
        model, optimizer = make_model_and_optimizer()
        train_loader, validation_loader = make_loaders()
        long_run_id = "ra-" + "configuracion-muy-larga-" * 12

        with tempfile.TemporaryDirectory() as temp_dir:
            root = Path(temp_dir)
            result = train_classifier(
                model=model,
                train_loader=train_loader,
                validation_loader=validation_loader,
                loss_function=nn.CrossEntropyLoss(),
                optimizer=optimizer,
                config=TrainingConfig(
                    epochs=1,
                    run_id=long_run_id,
                    storage_id="cfg-a1b2c3d4",
                    output_dir=root / "runs",
                    device="cpu",
                    tensorboard_enabled=True,
                    tensorboard_log_dir=root / "tensorboard",
                ),
            )

            # El ID descriptivo se conserva, pero las rutas físicas usan el alias corto.
            self.assertEqual(result.run_dir.name, "cfg-a1b2c3d4")
            assert result.tensorboard_dir is not None
            self.assertEqual(result.tensorboard_dir.name, "cfg-a1b2c3d4")
            self.assertTrue(
                list(result.tensorboard_dir.glob("events.out.tfevents.*"))
            )

    def test_seed_everything_repeats_python_numpy_and_torch(self) -> None:
        seed_everything(17)
        first = (random.random(), np.random.random(), torch.rand(1).item())
        seed_everything(17)
        second = (random.random(), np.random.random(), torch.rand(1).item())

        # Los tres generadores usados por el entrenador deben repetirse.
        self.assertEqual(first, second)

    def test_auto_device_prefers_cuda_when_available(self) -> None:
        expected = "cuda" if torch.cuda.is_available() else "cpu"

        # La selección automática debe usar la GPU siempre que PyTorch la detecte.
        self.assertEqual(resolve_device("auto").type, expected)

    @unittest.skipUnless(torch.cuda.is_available(), "CUDA no está disponible")
    def test_reduced_training_runs_on_cuda_and_records_memory(self) -> None:
        model, optimizer = make_model_and_optimizer()
        # Crea momentos AdamW en CPU para comprobar que el entrenador los migra.
        cpu_features = torch.tensor([[1.0, 0.0], [0.0, 1.0]])
        cpu_labels = torch.tensor([0, 1])
        cpu_loss = nn.CrossEntropyLoss()(model(cpu_features), cpu_labels)
        cpu_loss.backward()
        optimizer.step()
        optimizer.zero_grad()
        self.assertTrue(
            all(
                value.device.type == "cpu"
                for state in optimizer.state.values()
                for value in state.values()
                if isinstance(value, torch.Tensor)
            )
        )
        train_loader, validation_loader = make_loaders()

        with tempfile.TemporaryDirectory() as temp_dir:
            result = train_classifier(
                model=model,
                train_loader=train_loader,
                validation_loader=validation_loader,
                loss_function=nn.CrossEntropyLoss(),
                optimizer=optimizer,
                config=TrainingConfig(
                    epochs=1,
                    run_id="reduced-cuda",
                    output_dir=Path(temp_dir),
                    device="cuda",
                ),
            )

        # Modelo, batches y pérdida deben completar el run en la GPU real.
        self.assertEqual(result.device.type, "cuda")
        max_cuda_memory = result.max_cuda_memory_bytes
        assert max_cuda_memory is not None
        self.assertGreater(max_cuda_memory, 0)
        self.assertTrue(all(parameter.device.type == "cuda" for parameter in model.parameters()))
        self.assertTrue(
            all(
                value.device.type == "cuda"
                for state in optimizer.state.values()
                for value in state.values()
                if isinstance(value, torch.Tensor)
            )
        )


if __name__ == "__main__":
    unittest.main()
