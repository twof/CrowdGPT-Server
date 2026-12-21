"""Which country a request comes from: Cloudflare's CF-IPCountry, else a lookup by IP.

The IP lookup needs one of:
  pip install iptocc     # ~2 MB, data bundled, no external file
  pip install geoip2     # needs GeoLite2-Country.mmdb in the server's home directory
"""
import logging
from pathlib import Path
from typing import Optional

from fastapi import Request

from crowdgpt_server.client_ip import get_client_ip, peer_in_trusted

log = logging.getLogger(__name__)


class CountryLookup:
    def __init__(self, mmdb: Path):
        self.backend: Optional[str] = None
        self._iptocc = None
        self._geoip2_reader = None
        try:
            from iptocc import country_code
            self._iptocc = country_code
            self.backend = "iptocc"
        except ImportError:
            try:
                import geoip2.database
                if mmdb.exists():
                    self._geoip2_reader = geoip2.database.Reader(str(mmdb))
                    self.backend = "geoip2"
            except ImportError:
                pass
        if self.backend:
            log.info(f"🌍 IP country fallback: {self.backend}")
        else:
            log.info("🌍 IP country fallback: DISABLED (pip install iptocc to enable)")

    def by_ip(self, ip: str) -> Optional[str]:
        """Best-effort ISO-3166 alpha-2 country from an IP. Returns None on miss."""
        if not ip or ip == "unknown":
            return None
        ip = ip.strip("[]")
        if self._iptocc is not None:
            try:
                cc = self._iptocc(ip)
                if cc and len(cc) == 2 and cc.upper() != "XX":
                    return cc.upper()
            except Exception:
                return None
        elif self._geoip2_reader is not None:
            try:
                resp = self._geoip2_reader.country(ip)
                if resp and resp.country.iso_code:
                    return resp.country.iso_code.upper()
            except Exception:
                return None
        return None

    def for_request(self, request: Request) -> Optional[str]:
        """Prefer cf-ipcountry when the peer is trusted.
        Fall back to IP-based lookup so this works even without Cloudflare."""
        raw = request.headers.get("cf-ipcountry")
        if raw:
            cc = raw.strip().upper()
            if len(cc) == 2 and cc != "XX":
                if peer_in_trusted(request):
                    return cc
        return self.by_ip(get_client_ip(request))


try:
    import pycountry as _pycountry
except ImportError:
    _pycountry = None

_ALPHA2_NUMERIC: Optional[dict] = None

def alpha2_to_numeric(cc: str) -> Optional[str]:
    """'US' -> '840'. pycountry when available, else a built-in fallback
    for the ~60 most likely countries (enough to render the map even
    if you don't install pycountry)."""
    global _ALPHA2_NUMERIC
    if _ALPHA2_NUMERIC is None:
        m: dict = {}
        if _pycountry is not None:
            for c in _pycountry.countries:
                a, n = getattr(c, "alpha_2", None), getattr(c, "numeric", None)
                if a and n:
                    m[a.upper()] = n
        if not m:
            m = {
                "US":"840","GB":"826","FR":"250","DE":"276","JP":"392","CN":"156",
                "IN":"356","BR":"076","RU":"643","CA":"124","AU":"036","NL":"528",
                "ES":"724","IT":"380","KR":"410","MX":"484","PL":"616","SE":"752",
                "NO":"578","FI":"246","DK":"208","CH":"756","AT":"040","BE":"056",
                "IE":"372","PT":"620","GR":"300","TR":"792","IL":"376","AE":"784",
                "SA":"682","ZA":"710","NG":"566","EG":"818","KE":"404","AR":"032",
                "CL":"152","CO":"170","PE":"604","VE":"862","UA":"804","CZ":"203",
                "RO":"642","HU":"348","BG":"100","SG":"702","MY":"458","TH":"764",
                "VN":"704","PH":"608","ID":"360","NZ":"554","HK":"344","TW":"158",
                "XK":"383",
            }
        _ALPHA2_NUMERIC = m
    return _ALPHA2_NUMERIC.get((cc or "").upper())
