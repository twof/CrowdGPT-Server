"""Stamping each request's country on the client that sent it."""
from typing import Dict, Optional

from fastapi import Request

from crowdgpt_server.auth.dependencies import get_client_key
from crowdgpt_server.client_ip import get_client_ip
from crowdgpt_server.geo.lookup import CountryLookup
from crowdgpt_server.geo.store import CountryStore


def stamp_client_country(request: Request, lookup: CountryLookup, countries: CountryStore,
                         client_hardware: Dict[str, dict]) -> Optional[str]:
    """Stamp client_hardware[ck]['country'] and persist to the country store.
    Cheap, idempotent, safe to call on every request."""
    try:
        cc = lookup.for_request(request)
        if not cc:
            return None
        ck = get_client_key(request)
        hw = client_hardware.get(ck)
        if hw is not None and hw.get("country") != cc:
            hw["country"] = cc
        countries.record(ck, cc, get_client_ip(request))
        return cc
    except Exception:
        return None
