"""Identificadores reversibles de ejecución para la Ruta B."""

from __future__ import annotations

from .trainer import RouteARunIdInfo, build_route_a_run_id, parse_route_a_run_id

RouteBRunIdInfo = RouteARunIdInfo


def build_route_b_run_id(**kwargs: object) -> str:
    """Construye un run_id de B con los mismos campos reversibles que A."""
    route_a_id = build_route_a_run_id(**kwargs)  # type: ignore[arg-type]
    return "rb" + route_a_id[2:]


def parse_route_b_run_id(run_id: str) -> RouteBRunIdInfo:
    """Recupera la configuración codificada en un run_id de B."""
    if not run_id.startswith("rb-"):
        raise ValueError(f"run_id de Ruta B no válido: {run_id!r}")
    return parse_route_a_run_id("ra" + run_id[2:])
