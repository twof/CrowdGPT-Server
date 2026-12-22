"""What a client says about its machine in the headers of /fl/task; matchmaking pairs clients by it."""
import logging
import math
import time
from typing import Mapping, Optional, Tuple

from crowdgpt_server.pools.compat import backend_forces_fp32
from crowdgpt_server.pools.gpu import force_fp32_arch, gpu_arch_class, infer_compute_cap
from crowdgpt_server.tasks.requirements import parse_model_versions

log = logging.getLogger(__name__)


def parse_flag(v) -> Optional[bool]:
    if v is None: return None
    s = str(v).strip().lower()
    if s in ("1", "true", "yes"): return True
    if s in ("0", "false", "no"): return False
    return None


def parse_rate(v, max_rate: float) -> Optional[float]:
    """X-Client-Tokens-Per-Sec: training throughput the client measured on its own recent
    tasks.  None when absent, unparsable, non-finite or <= 0; clamped to `max_rate`.
    Self-reported, so it is only ever used to LOWER a pool's step count (TaskSizer.throughput_step_cap)."""
    if v is None: return None
    try: rate = float(str(v).strip())
    except (TypeError, ValueError): return None
    if not math.isfinite(rate) or rate <= 0: return None
    return min(rate, float(max_rate))


def parse_batch_sizes(headers: Mapping[str, str], model_version: str) -> Tuple[int, int]:
    """Return ``(bs, bs_declared)`` from client headers.

    On v1.7 (4096-token context), prefer ``X-Client-Batch-Size-V17`` /
    ``X-Client-Batch-Size-Declared-V17`` when supplied so 2048-token v1.6 sizing
    does not over-size borderline GPUs; v1.6 always reads the standard headers.
    """
    def read(name: str) -> int:
        raw = headers.get(name)
        if model_version == "v1.7": raw = headers.get(f"{name}-V17") or raw
        try: return max(0, int(raw or 0))
        except (TypeError, ValueError): return 0
    return read("X-Client-Batch-Size"), read("X-Client-Batch-Size-Declared")


def describe_client(headers: Mapping[str, str], *, client_ip: str, client_key: str, model_version: str, max_rate: float) -> dict:
    gpu, backend = headers.get("X-Client-Gpu-Name") or "", headers.get("X-Client-Backend") or ""
    bs, bs_declared = parse_batch_sizes(headers, model_version)
    kernel = (headers.get("X-Client-DeltaNet-Kernel") or "").strip().lower()
    hw = {
        "backend": backend.upper(),
        "bs": bs,
        # Declared at startup; an OOM downscale lowers "bs" but not this, so a
        # volunteer that runs out of VRAM keeps one identity for its whole life.
        "bs_declared": bs_declared,
        "oom_downscales": int(headers.get("X-Client-Oom-Downscales") or 0),
        "vram_gb": float(headers.get("X-Client-Vram-Gb") or 0.0),
        # Measured training throughput; None from clients that do not send it (or send junk).
        "tok_s": parse_rate(headers.get("X-Client-Tokens-Per-Sec"), max_rate),
        "tok_s_bf16": parse_rate(headers.get("X-Client-Tokens-Per-Sec-Bf16"), max_rate),
        "tok_s_fp32": parse_rate(headers.get("X-Client-Tokens-Per-Sec-Fp32"), max_rate),
        "gpu": gpu,
        "autocast": (headers.get("X-Client-Autocast") or "any").lower(),
        "optim": (headers.get("X-Client-Optim") or "any").lower(),
        # the optimizer of a pool is decided by what its weakest member can run
        "optim_can_fp32": parse_flag(headers.get("X-Client-Optim-Can-Fp32")),
        "optim_can_8bit": parse_flag(headers.get("X-Client-Optim-Can-8bit")),
        # prefer the header; infer from the GPU name when absent
        "compute_cap": (headers.get("X-Client-Compute-Cap") or "").lower().strip() or infer_compute_cap(gpu, backend),
        "client_ip": client_ip,             # used by the same-actor pool check
        "engram": headers.get("X-Client-Engram", "1") != "0",
        "engram_codec": (headers.get("X-Client-Engram-Codec") or "bf16").strip().lower(),
        "compiled": parse_flag(headers.get("X-Client-Compiled")),
        "supports_target_lr": parse_flag(headers.get("X-Client-Target-Lr")) is True,
        "supports_target_warmup": parse_flag(headers.get("X-Client-Target-Warmup")) is True,
        "model_versions": sorted(parse_model_versions(headers.get("X-Client-Model-Versions"))),
        "deltanet_kernel": kernel if kernel in ("fla", "torch") else "",
        "last_seen": time.time(),
    }
    # ── Force fp32 for legacy/divergent archs and WebGPU ──
    # DirectML always (its reported name is display-only and must not un-force fp32; see Compatibility.signature).
    # WebGPU has no bf16 type in WGSL, so browser pools are always fp32 and AdamW fp32.
    if hw["backend"] == "WEBGPU":
        hw.update(optim="adamw_fp32", optim_can_fp32=True, optim_can_8bit=False)
    if backend_forces_fp32(hw["backend"]) or force_fp32_arch(gpu):
        native_ac, hw["autocast"] = hw["autocast"], "fp32"
        # Only when it actually changes something: a client that is already fp32 (MPS, CPU, a
        # pre-degraded card) re-polls every few seconds, and logging "was=fp32" each time wrote
        # 11 693 of the log's 27 207 forcing-fp32 lines, burying the refusals that matter.
        if native_ac != "fp32":
            log.info(f"⚙️ {client_key}: forcing fp32 (gpu='{gpu or '?'}', arch={gpu_arch_class(gpu)}, was={native_ac})")
    return hw
