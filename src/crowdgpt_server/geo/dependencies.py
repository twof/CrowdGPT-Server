"""What the geo routes ask FastAPI for."""
from dataclasses import dataclass
from typing import Annotated, Any, Dict

from fastapi import Depends, Request

from crowdgpt_server.geo.lookup import CountryLookup
from crowdgpt_server.geo.store import CountryStore


@dataclass(frozen=True)
class LiveClients:
    """The coordinator's own in-memory state, by reference: server.py keeps updating these dicts."""
    active: Dict[str, float]          # client key -> last seen
    hardware: Dict[str, dict]         # client key -> reported hardware, with its country
    round_state: Dict[str, Any]
    config: Dict[str, Any]            # FL_CONFIG


def get_countries(request: Request) -> CountryStore:
    return request.app.state.countries


def get_country_lookup(request: Request) -> CountryLookup:
    return request.app.state.country_lookup


def get_live_clients(request: Request) -> LiveClients:
    return request.app.state.live_clients


Countries = Annotated[CountryStore, Depends(get_countries)]
Live = Annotated[LiveClients, Depends(get_live_clients)]
Lookup = Annotated[CountryLookup, Depends(get_country_lookup)]
