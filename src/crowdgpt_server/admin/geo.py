"""Admin checks on country tracking. Every route here needs the admin secret."""
import time

from fastapi import APIRouter, Depends, HTTPException, Request

from crowdgpt_server.admin.dependencies import require_admin
from crowdgpt_server.client_ip import TRUSTED_PROXY_NETS, get_client_ip, peer_in_trusted
from crowdgpt_server.geo.dependencies import Countries, Live, Lookup

router = APIRouter(dependencies=[Depends(require_admin)])


@router.get("/api/admin/geo_debug")
def admin_geo_debug(request: Request, countries: Countries, live: Live, lookup: Lookup):
    """One-shot diagnostic: tells you exactly what the server sees."""
    now = time.time()
    peer = request.client.host if request.client else "?"
    return {
        "backend": lookup.backend or "disabled",
        "self": {
            "peer_ip":          peer,
            "is_trusted":       peer_in_trusted(request),
            "trusted_nets":     [str(n) for n in TRUSTED_PROXY_NETS],
            "cf_ipcountry":     request.headers.get("cf-ipcountry"),
            "cf_connecting":    request.headers.get("cf-connecting-ip"),
            "resolved_ip":      get_client_ip(request),
            "resolved_country": lookup.for_request(request),
        },
        "counts": {
            "active_clients":           len(live.active),
            "client_hardware":          len(live.hardware),
            "hardware_with_country":    sum(1 for hw in live.hardware.values() if hw.get("country")),
            "user_countries_persisted": len(countries.entries),
        },
        "sample_hardware": [
            {"ck": ck[:40], "country": hw.get("country"),
             "age_s": int(now - hw.get("last_seen", now))}
            for ck, hw in list(live.hardware.items())[:10]
        ],
    }


@router.post("/api/admin/test_country")
def admin_test_country(countries: Countries, live: Live, client_key: str = "", country: str = ""):
    """Inject a fake country for a fake client — proves the map works."""
    cc = (country or "").upper()
    if len(cc) != 2: raise HTTPException(400, "country must be 2 letters")
    if not client_key: raise HTTPException(400, "client_key required")
    hw = live.hardware.setdefault(client_key, {})
    hw["country"] = cc
    hw["last_seen"] = time.time()
    live.active[client_key] = time.time()
    countries.record(client_key, cc, "0.0.0.0")
    return {"ok": True, "client_key": client_key, "country": cc}
