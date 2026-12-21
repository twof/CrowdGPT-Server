"""What a reported GPU name says about the card. Pools group clients by these classes."""
import re
from typing import Dict


def gpu_arch_class(gpu_name: str) -> str:
    g = (gpu_name or "").lower().strip()
    if not g: return "unknown"
    if any(x in g for x in ("gb10","gb200","b100","b200","dgx spark","grace blackwell")): return "blackwell_dc"
    if "rtx pro" in g and "blackwell" in g: return "blackwell_rtx"   # RTX PRO 4000-6000 Blackwell, sm_120
    if any(x in g for x in ("5090","5080","5070","5060","5050","rtx 50")): return "blackwell_rtx"
    if any(x in g for x in ("h100","h200","gh200","hopper")): return "hopper"
    if any(x in g for x in ("4090","4080","4070","4060","4050","rtx 40","l4 ","l40","rtx 6000 ada")) or g.endswith(" l4"): return "ada"
    if any(x in g for x in ("3090","3080","3070","3060","3050","rtx 30","a100","a6000","a5000","a4000","a10g","a10","a30","a40")): return "ampere"
    if any(x in g for x in ("2080","2070","2060","rtx 20","t4","titan rtx","quadro rtx")): return "turing"
    if any(x in g for x in ("1080","1070","1060","1050","titan x","titan v")): return "pascal"
    if "v100" in g: return "volta"
    if "arc" in g: return "intel_arc"
    if any(x in g for x in ("radeon","mi250","mi300","mi210","mi100")): return "rocm"
    return "unknown"


def gpu_card_class(gpu_name: str) -> str:
    g = (gpu_name or "").lower().strip()
    if not g: return "unknown"
    if any(x in g for x in ("gb10","dgx spark","grace blackwell")): return "gb10"
    if "rtx pro" in g:   # RTX PRO Blackwell: 6000, 5000, 4500, 4000, 2000
        for x in ("6000", "5000", "4500", "4000", "2000"):
            if f"rtx pro {x}" in g: return f"rtx pro {x}"
    for x in ("5090","5080","5070","5060","5050","h100","h200","gh200",
              "4090","4080","4070","4060","4050","3090","3080","3070","3060","3050",
              "2080","2070","2060","1660","1650","1080","1070","1060","1050"):
        if x in g: return x
    if "l40" in g: return "l40"
    if "l4 " in g or g.endswith(" l4"): return "l4"
    for x in ("a100","a6000","a5000","a4000","a10g","a10","a30","a40"):
        if x in g: return x
    if "t4" in g: return "t4"
    if "v100" in g: return "v100"
    return gpu_arch_class(gpu_name)


def gpu_display_class(gpu_name: str) -> str:
    """Public-page family bucket for an AMD card name ('' when not an AMD
    card we can place). Display only: matchmaking keeps using gpu_arch_class,
    so this never changes who pairs with whom (DirectML clients are exempted
    from name-derived arch/cc entirely, see Compatibility.signature). The client already
    sends the full marketing name (torch.cuda.get_device_name on ROCm, the
    DirectML device name on Windows), so no client update is needed for these
    labels to appear. gfxNNN names are accepted too in case a runtime reports
    the ISA target instead of the marketing name."""
    g = (gpu_name or "").lower().strip()
    if not g: return ""
    if any(x in g for x in ("mi300", "mi325", "mi350")): return "cdna3"
    if any(x in g for x in ("mi250", "mi210", "mi200")): return "cdna2"
    if "mi100" in g: return "cdna1"
    if any(x in g for x in ("780m", "760m", "680m", "660m", "890m", "880m", "860m", "840m", "830m", "810m", "8060s", "8050s")):
        return "amd_igpu"
    rx = 0
    i = g.find("rx")
    if i >= 0:
        digits = ""
        for ch in g[i + 2:].lstrip(" .-"):
            if not ch.isdigit(): break
            digits += ch
        if digits: rx = int(digits)
    if 9000 <= rx <= 9999: return "rdna4"
    if 7600 <= rx <= 7999: return "rdna3"
    if 6300 <= rx <= 6999: return "rdna2"
    if 5300 <= rx <= 5799: return "rdna1"
    if 460 <= rx <= 599: return "polaris"
    if "vega" in g or "radeon vii" in g:
        return "vega" if any(x in g for x in ("64", "56", "vii", "frontier")) else "amd_igpu"
    if "gfx" in g:
        if "gfx90a" in g: return "cdna2"
        j = g.find("gfx")
        digits = ""
        for ch in g[j + 3:]:
            if not ch.isdigit(): break
            digits += ch
        gfx = int(digits) if digits else 0
        if gfx in (902, 909, 1034, 1035, 1036, 1103, 1150, 1151, 1152, 1153): return "amd_igpu"   # APU iGPU targets (Vega/RDNA2/RDNA3)
        if 1200 <= gfx <= 1299: return "rdna4"
        if 1100 <= gfx <= 1199: return "rdna3"
        if 1030 <= gfx <= 1039: return "rdna2"
        if 1010 <= gfx <= 1019: return "rdna1"
        if gfx in (942, 950): return "cdna3"
        if gfx == 908: return "cdna1"
        if gfx in (900, 901, 906): return "vega"
        if 800 <= gfx <= 899: return "polaris"
    if "radeon" in g and "graphics" in g: return "amd_igpu"
    return ""


def force_fp32_arch(gpu_name: str) -> bool:
    a = gpu_arch_class(gpu_name)
    return a in ("pascal", "turing", "volta", "hopper", "blackwell_dc", "unknown")

def pool_hardware_breakdown(pool_list, hardware: Dict[str, dict]) -> dict:
    """breakdown keyed 'backend-autocast-family' (the public network page and
    the client dashboard read this verbatim). The family slot is per client:
    an AMD client's own card family from its reported GPU name when it is
    still known, else the pool signature's arch class. Counting the pool
    creator's family for every member (the old behaviour) is what collapsed
    all AMD cards onto one 'rocm' row while NVIDIA split by generation.
    Clients are counted per member, but a pool's status counts once, under
    its first member's family row, so pool totals never double-count."""
    breakdown = {}
    for pool in pool_list:
        sig = pool.get("hardware_sig", ())
        if len(sig) < 5: continue
        clients = pool.get("clients", [])
        keys = []
        for c in clients:
            gpu = (hardware.get(c) or {}).get("gpu") or ""
            key = f"{sig[0]}-{sig[2]}-{gpu_display_class(gpu) or sig[4]}"
            keys.append(key)
            breakdown.setdefault(key, {
                "forming": 0, "training": 0, "idle": 0, "completing": 0, "clients": 0
            })["clients"] += 1
        if not keys:
            keys = [f"{sig[0]}-{sig[2]}-{sig[4]}"]
            breakdown.setdefault(keys[0], {
                "forming": 0, "training": 0, "idle": 0, "completing": 0, "clients": 0
            })
        status = pool.get("status")
        if status in ("forming", "training", "idle", "completing"):
            breakdown[keys[0]][status] += 1
    return breakdown

def infer_compute_cap(gpu_name: str, backend: str) -> str:
    """Fallback cc inference from GPU name when the client doesn't send
    X-Client-Compute-Cap. Client header (when present) is authoritative."""
    b = (backend or "").upper()
    if b == "ROCM": return "gfx_unknown"
    if b == "DIRECTML": return ""   # name is display-only for DirectML; inferring cc from it would change pooling (see Compatibility.signature)
    if b == "XPU": return infer_xpu_family(gpu_name)
    g = (gpu_name or "").lower().strip()
    if not g: return ""
    if any(x in g for x in ("gb10","dgx spark")):                          return "sm_121"
    if any(x in g for x in ("gb200","b100","b200","grace blackwell")):     return "sm_100"
    if "rtx pro" in g and "blackwell" in g:                                 return "sm_120"
    if any(x in g for x in ("5090","5080","5070","5060","5050","rtx 50")): return "sm_120"
    if any(x in g for x in ("h100","h200","gh200","hopper")):              return "sm_90"
    if any(x in g for x in ("4090","4080","4070","4060","4050","rtx 40",
                            "l4 ","l40","rtx 6000 ada")) or g.endswith(" l4"): return "sm_89"
    if "a100" in g:                                                         return "sm_80"
    if any(x in g for x in ("3090","3080","3070","3060","3050","rtx 30",
                            "a6000","a5000","a4000","a10g","a10","a30","a40")): return "sm_86"
    if any(x in g for x in ("2080","2070","2060","rtx 20","t4","titan rtx",
                            "quadro rtx")):                                 return "sm_75"
    if "v100" in g:                                                         return "sm_70"
    if any(x in g for x in ("1080","1070","1060","1050","titan x")):        return "sm_61"
    return ""

def infer_xpu_family(gpu_name: str) -> str:
    """Intel GPU generation for an XPU client. Clients send no compute cap for
    XPU, and bf16 pools in "arch"/"strict" mode reject an empty one, so without
    this every bf16 XPU client sat alone in its own pool."""
    g = (gpu_name or "").lower()
    if "max" in g and "data center" in g:            return "xe_hpc"
    if "flex" in g and "data center" in g:           return "xe_hpg"
    if re.search(r"\barc\D*\bb\d{2,3}\b", g):        return "xe2_hpg"   # Battlemage: B570, B580, Pro B60
    if re.search(r"\barc\D*\ba\d{2,3}m?\b", g):      return "xe_hpg"    # Alchemist: A380, A770, Pro A60
    if re.search(r"\b1[34]0v\b", g):                 return "xe2_lpg"   # Lunar Lake iGPU
    if "arc" in g:                                   return "xe_lpg"    # Meteor/Arrow Lake iGPU "Arc Graphics"
    return "xpu_unknown"
