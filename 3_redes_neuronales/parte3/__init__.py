"""Modelos neuronales y utilidades de la Parte 3."""

from .artifacts import EvaluationArtifactPaths, export_evaluation_artifacts
from .checkpointing import (
    CheckpointMetadata,
    EarlyStopping,
    EarlyStoppingDecision,
    LoadedRouteAModel,
    load_route_a_model_checkpoint,
    restore_checkpoint,
    save_checkpoint_atomic,
)
from .checkpointing_b import LoadedRouteBModel, load_route_b_model_checkpoint
from .checkpointing_c import load_route_c_metadata, save_route_c_checkpoint
from .data import (
    ClassMapping,
    DataContractError,
    RouteAData,
    RouteAPaths,
    SplitData,
    TrainScalingStats,
    load_word2vec_data,
)
from .data_b import (
    MiniLMInputMetadata,
    RouteBData,
    RouteBPaths,
    load_minilm_data,
)
from .data_c import RouteCData, RouteCPaths, TextSplitData, load_text_data
from .evaluation import EvaluationResult, evaluate_classifier
from .loaders import (
    DataLoaderConfig,
    RouteADataLoaders,
    VectorClassificationDataset,
    build_route_a_dataloaders,
    move_batch_to_device,
)
from .loaders_b import RouteBDataLoaders, build_route_b_dataloaders
from .loaders_c import (
    RouteCDataLoaders,
    TextClassificationDataset,
    build_route_c_dataloaders,
)
from .losses import (
    ClassWeightInfo,
    ClassWeighting,
    LossConfig,
    build_classification_loss,
    compute_balanced_class_weights,
)
from .model import ActivationName, MLPClassifier, MLPConfig, build_route_a_mlp
from .model_b import build_route_b_mlp
from .model_c import (
    LoadedRouteCModel,
    build_route_c_model,
    load_route_c_model_checkpoint,
    load_route_c_tokenizer,
)
from .tracking import EpochMetrics, TensorBoardMonitor, TrainingHistory
from .trainer import (
    BestCheckpointConfig,
    DeviceRequest,
    RouteARunIdInfo,
    TrainingConfig,
    TrainingResult,
    build_route_a_run_id,
    parse_route_a_run_id,
    resolve_device,
    seed_everything,
    train_classifier,
)
from .trainer_b import (
    RouteBRunIdInfo,
    build_route_b_run_id,
    parse_route_b_run_id,
)
from .trainer_c import (
    RouteCEvaluation,
    RouteCTrainingConfig,
    RouteCTrainingResult,
    evaluate_route_c,
    train_route_c,
)

__all__ = [
    "ActivationName",
    "BestCheckpointConfig",
    "CheckpointMetadata",
    "ClassMapping",
    "ClassWeightInfo",
    "ClassWeighting",
    "DataContractError",
    "DataLoaderConfig",
    "DeviceRequest",
    "EarlyStopping",
    "EarlyStoppingDecision",
    "EpochMetrics",
    "EvaluationArtifactPaths",
    "EvaluationResult",
    "LoadedRouteAModel",
    "LoadedRouteBModel",
    "LoadedRouteCModel",
    "LossConfig",
    "MLPClassifier",
    "MLPConfig",
    "MiniLMInputMetadata",
    "RouteAData",
    "RouteADataLoaders",
    "RouteAPaths",
    "RouteARunIdInfo",
    "RouteBData",
    "RouteBDataLoaders",
    "RouteBPaths",
    "RouteBRunIdInfo",
    "RouteCData",
    "RouteCDataLoaders",
    "RouteCEvaluation",
    "RouteCPaths",
    "RouteCTrainingConfig",
    "RouteCTrainingResult",
    "SplitData",
    "TensorBoardMonitor",
    "TextClassificationDataset",
    "TextSplitData",
    "TrainScalingStats",
    "TrainingConfig",
    "TrainingHistory",
    "TrainingResult",
    "VectorClassificationDataset",
    "build_classification_loss",
    "build_route_a_dataloaders",
    "build_route_a_mlp",
    "build_route_a_run_id",
    "build_route_b_dataloaders",
    "build_route_b_mlp",
    "build_route_b_run_id",
    "build_route_c_dataloaders",
    "build_route_c_model",
    "compute_balanced_class_weights",
    "evaluate_classifier",
    "evaluate_route_c",
    "export_evaluation_artifacts",
    "load_minilm_data",
    "load_route_a_model_checkpoint",
    "load_route_b_model_checkpoint",
    "load_route_c_metadata",
    "load_route_c_model_checkpoint",
    "load_route_c_tokenizer",
    "load_text_data",
    "load_word2vec_data",
    "move_batch_to_device",
    "parse_route_a_run_id",
    "parse_route_b_run_id",
    "resolve_device",
    "restore_checkpoint",
    "save_checkpoint_atomic",
    "save_route_c_checkpoint",
    "seed_everything",
    "train_classifier",
    "train_route_c",
]
