"""Depends providers for services shared by several routers.

The app owns its services: server.py puts them on ``app.state``, and handlers reach them with
``Depends``. A test builds its own app with its own services, or swaps one with
``app.dependency_overrides``. Domain-specific providers live with their domain (auth/dependencies.py).
"""
from dataclasses import dataclass
from typing import Annotated, Any, Dict, Optional

from fastapi import Depends, Request

from crowdgpt_server.client_version import ClientVersionGate
from crowdgpt_server.public_log import PublicLog


@dataclass(frozen=True)
class Settings:
    """The server's settings, as the dicts server.py fills from the environment."""
    cross_check: Dict[str, Any]
    matchmaking: Dict[str, Any]


def get_orchestrator(request: Request) -> Optional[Any]:
    """The durable orchestrator, or None when its package or database is unavailable."""
    return request.app.state.orch


def get_node_registry(request: Request) -> Optional[Any]:
    """The orchestrator's node registry, or None without an orchestrator."""
    return request.app.state.nodes


def get_public_log(request: Request) -> PublicLog:
    return request.app.state.public_log


def get_client_versions(request: Request) -> ClientVersionGate:
    return request.app.state.client_versions


def get_settings(request: Request) -> Settings:
    return request.app.state.settings


Orch = Annotated[Optional[Any], Depends(get_orchestrator)]
Nodes = Annotated[Optional[Any], Depends(get_node_registry)]
Pub = Annotated[PublicLog, Depends(get_public_log)]
Versions = Annotated[ClientVersionGate, Depends(get_client_versions)]
Config = Annotated[Settings, Depends(get_settings)]
