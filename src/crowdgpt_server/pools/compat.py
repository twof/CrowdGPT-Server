"""Which clients may share a pool, and the precision, optimizer and kernel the pool trains with.

Members of a pool are cross-checked against each other, so they must all run the same math.
"""
from typing import Dict, Optional

from crowdgpt_server.pools.gpu import gpu_arch_class, gpu_card_class


def norm_opt(s) -> str:
    s = str(s or "any").lower()
    if s in ("adamw32", "adamw_fp32", "adamw", "fp32"): return "adamw_fp32"
    if s in ("adamw8", "adamw_8bit", "8bit", "adamw8bit"): return "adamw8bit"
    return s


def autocast_rank(pool_or_sig) -> int:
    """Rank autocast precision for matchmaking priority.
    Lower = higher priority. FP32 (0) beats BF16 (1) beats any/other (2)."""
    try:
        if isinstance(pool_or_sig, dict):
            sig = pool_or_sig.get("hardware_sig") or ()
        else:
            sig = pool_or_sig
        ac = (sig[2] if len(sig) > 2 else "any") or "any"
        ac = str(ac).lower()
    except Exception:
        ac = "any"
    if ac == "fp32": return 0
    if ac == "bf16": return 1
    return 2


def backend_forces_fp32(backend: str) -> bool:
    """Backends whose pools always train in fp32 regardless of what the client asks for.
    WebGPU has no bf16 type; DirectML already forced fp32 via its display-only card name."""
    return (backend or "").strip().upper() in ("DIRECTML", "WEBGPU")


class Compatibility:
    """Reads what each client reported from ``hardware``, which server.py keeps updating."""

    def __init__(self, hardware: Dict[str, dict], bf16: str, model_version: str):
        self.hardware = hardware            # client key -> reported hardware
        self.bf16 = bf16                    # POOL_BF16: "off", "arch", "strict" or "on"
        self.model_version = model_version

    def signature(self, client_key: str) -> tuple:
        hw = self.hardware.get(client_key) or {}
        backend  = (hw.get("backend")  or "?").upper()
        bs       = int(hw.get("bs") or 0)
        # Bucket on the value the client declared at startup, never on the live one:
        # a 16 GB card that halves its batch after an OOM is the same machine, and
        # re-bucketing it here is what made its deltas look like a different peer's.
        declared = int(hw.get("bs_declared") or 0) or bs
        bucket   = (1 << (declared.bit_length() - 1)) if declared > 0 else 0
        autocast = (hw.get("autocast") or "any").lower()
        if self.bf16 == "off": autocast = "fp32"     # pools never train in bf16; fp32 pools accept any client
        optim    = (hw.get("optim")    or "any").lower()
        gpu      = hw.get("gpu") or ""
        cc       = (hw.get("compute_cap") or "").lower()
        engram   = bool(hw.get("engram", True))
        compiled = hw.get("compiled")   # True / False from 4.23+ X-Client-Compiled, None for legacy
        # DirectML clients now report their real card name for the public page's
        # family labels, but that name must not enter matchmaking: a DirectML
        # client used to arrive as arch/card "unknown" with no cc, and it must
        # keep pooling exactly as before (see gpu_display_class).
        if backend == "DIRECTML":
            arch = card = "unknown"
            cc = ""
        else:
            arch, card = gpu_arch_class(gpu), gpu_card_class(gpu)
        sig = (backend, bucket, autocast, optim, arch, card, cc, engram, compiled)
        if self.model_version == "v1.7":
            dn_kernel = (hw.get("deltanet_kernel") or "").strip().lower() or None
            return sig + (dn_kernel,)
        return sig

    def compatible(self, client_sig: tuple, pool_sig: tuple, *, allow_fallback: bool = False) -> bool:
        """v2.3 ASYMMETRIC matching — backend exact, optimizer normalize+wildcard,
        autocast asymmetric (FP32 pool accepts anyone; BF16 pool requires bf16).

        Optimizer aliases:
          adamw32 / adamw_fp32 / adamw / fp32  → adamw_fp32
          adamw8 / adamw_8bit / 8bit           → adamw8bit
        By default (allow_fallback=False) fp32-AdamW and 8bit-AdamW do not mix, and bf16 pools
        require matching generation/cc. When allow_fallback=True (after FALLBACK_WAIT_S solo wait),
        cross-gen bf16 peers may pair into a forced-fp32 pool and adamw8bit/adamw_fp32 peers may
        pair into a forced-adamw_fp32 pool; target_autocast and target_optimizer then
        align every member on the exact same numerical path for the mandatory cross-check.

        Autocast rule (asymmetric):
          * FP32 pool: accepts bf16 OR fp32 clients (joiner trains in fp32 via
            task-payload crossCheck.targetAutocast).
          * BF16 pool: accepts only bf16-native clients (or fp32 clients under fallback,
            which forces the whole pool to fp32).
          * Other / any: require exact autocast match.

        Arch is intentionally ignored (cross-arch tolerated at 5× threshold)."""
        if len(client_sig) < 4 or len(pool_sig) < 4: return False
        if client_sig[0] != pool_sig[0]: return False  # backend exact
        # Pools saved before the Engram flag have 7-entry signatures; treat them as Engram pools.
        c_engram = client_sig[7] if len(client_sig) > 7 else True
        p_engram = pool_sig[7] if len(pool_sig) > 7 else True
        if c_engram != p_engram: return False  # an Engram-less delta has no Engram tail to merge

        # Separate compiled vs eager peers under strict matching when both report X-Client-Compiled
        # (legacy 8-entry signatures have None and stay compatible; starvation fallback still pairs).
        c_comp = client_sig[8] if len(client_sig) > 8 else None
        p_comp = pool_sig[8] if len(pool_sig) > 8 else None
        if not allow_fallback and c_comp is not None and p_comp is not None and c_comp != p_comp:
            return False

        # Crowd-v1.7 DeltaNet kernel cohorting (10th element, present only when MODEL_VERSION == "v1.7"):
        # Keep fla-core Triton peers and pure-PyTorch peers in separate pools under strict matching;
        # under starvation fallback, allow pairing and force targetDeltaNetKernel='torch' for parity.
        c_dn = client_sig[9] if len(client_sig) > 9 else None
        p_dn = pool_sig[9] if len(pool_sig) > 9 else None
        if not allow_fallback and c_dn is not None and p_dn is not None and c_dn != p_dn:
            return False

        c_opt = norm_opt(client_sig[3])
        p_opt = norm_opt(pool_sig[3])
        # Optimizers must match strictly unless starvation fallback is active, in which case
        # adamw8bit and adamw_fp32 may pair and target_optimizer forces adamw_fp32 for all.
        if c_opt != "any" and p_opt != "any" and c_opt != p_opt:
            if not (allow_fallback and {c_opt, p_opt} == {"adamw_fp32", "adamw8bit"}):
                return False

        pool_ac   = str((pool_sig[2]   if len(pool_sig)   > 2 else "any") or "any").lower()
        client_ac = str((client_sig[2] if len(client_sig) > 2 else "any") or "any").lower()
        if pool_ac == "fp32": return True
        if pool_ac == "bf16":
            if client_ac == "fp32" and allow_fallback:
                return True
            if client_ac != "bf16": return False
            if not allow_fallback and self.bf16 in ("arch", "strict"):
                # sig = (backend, bucket, autocast, optim, arch_class, card_class, cc)
                if len(client_sig) < 7 or len(pool_sig) < 7: return False
                if not client_sig[6] or client_sig[6] != pool_sig[6] or client_sig[4] != pool_sig[4]: return False   # same generation
                if self.bf16 == "strict" and client_sig[5] != pool_sig[5]: return False                                 # same card model
            return True
        return pool_ac == client_ac

    def compute_cap(self, client_key: str) -> str:
        return (self.hardware.get(client_key) or {}).get("compute_cap") or ""

    def pool_ccs(self, pool: dict) -> set:
        """Distinct compute capabilities across the pool's clients. Empty if unknown."""
        return {cc for c in pool["clients"] if (cc := self.compute_cap(c))}

    def pool_archs(self, pool: dict) -> set:
        """Distinct GPU arch classes across the pool's clients."""
        out = set()
        for c in pool["clients"]:
            hw = self.hardware.get(c) or {}
            if (hw.get("backend") or "").upper() == "DIRECTML": continue   # display-only name; arch stays unknown (see signature)
            a = gpu_arch_class(hw.get("gpu") or "")
            if a and a != "unknown":
                out.add(a)
        return out

    def pool_cards(self, pool: dict) -> set:
        """Distinct GPU card classes across the pool's clients."""
        out = set()
        for c in pool["clients"]:
            hw = self.hardware.get(c) or {}
            if (hw.get("backend") or "").upper() == "DIRECTML": continue
            card = gpu_card_class(hw.get("gpu") or "")
            if card and card != "unknown":
                out.add(card)
        return out

    def opt_caps(self, client_key: str) -> tuple:
        """Returns (can_fp32, can_8bit).
        Preference order:
          1. Explicit X-Client-Optim-Can-Fp32 / X-Client-Optim-Can-8bit headers (v2.6+)
          2. Fallback: infer can_8bit from reported native optimizer
             (can_fp32 is always True — every backend supports torch.optim.AdamW)
        """
        hw = self.hardware.get(client_key) or {}
        can_fp32 = hw.get("optim_can_fp32")
        can_8bit = hw.get("optim_can_8bit")
        if can_fp32 is None: can_fp32 = True
        if can_8bit is None:
            native = (hw.get("optim") or "").lower()
            can_8bit = native in ("adamw8bit", "adamw8", "adamw_8bit", "8bit")
        return bool(can_fp32), bool(can_8bit)

    def target_autocast(self, pool: dict) -> str:
        # Power-solo: preserve native autocast (single client, no cohort to match)
        if pool.get("power") and len(pool["clients"]) == 1:
            hw = self.hardware.get(pool["clients"][0]) or {}
            native = (hw.get("autocast") or "any").lower()
            return native if native in ("bf16", "fp32") else "fp32"

        if self.bf16 == "off": return "fp32"
        # If any member is native fp32, force fp32 for the whole pool.
        for c in pool["clients"]:
            if str((self.hardware.get(c) or {}).get("autocast") or "").lower() == "fp32":
                return "fp32"
        pccs = self.pool_ccs(pool)
        if len(pccs) > 1:
            # Mixed compute capabilities → fp32 for numerical alignment.
            return "fp32"
        if self.bf16 in ("arch", "strict") and len(self.pool_archs(pool)) > 1:
            return "fp32"
        if self.bf16 == "strict" and len(self.pool_cards(pool)) > 1:
            return "fp32"
        # Homogeneous (or unknown) → use the pool's creation autocast.
        pool_ac = str((pool["hardware_sig"][2] if len(pool["hardware_sig"]) > 2 else "any") or "any").lower()
        if pool_ac in ("fp32", "bf16"): return pool_ac
        return "bf16"   # unknown native → safe default for homogeneous pools

    def target_optimizer(self, pool: dict) -> str:
        """Pool-wide optimizer, decided by the WEAKEST LINK.
        - All members report can_8bit → 'adamw8bit'
        - Any member reports can_8bit=0 → 'adamw_fp32' (everyone downgrades)
        - Solo power user → honor native

        The pool activates with one shared optimizer, so every member runs the
        same algorithm and the cross-check sees the same numerical path.
        """
        if pool.get("power") and len(pool["clients"]) == 1:
            native = norm_opt((self.hardware.get(pool["clients"][0]) or {}).get("optim"))
            return "adamw8bit" if native == "adamw8bit" else "adamw_fp32"
        for c in pool["clients"]:
            _can_fp32, can_8bit = self.opt_caps(c)
            if not can_8bit:
                return "adamw_fp32"
        return "adamw8bit"

    def target_deltanet_kernel(self, pool: dict, target_autocast: Optional[str] = None) -> Optional[str]:
        """Pool-wide DeltaNet kernel for Crowd-v1.7 ('fla' or 'torch'), or None on v1.6.

        When the pool runs in fp32 (e.g. mixed GPU compute capabilities or FP32-only GPUs),
        always force deterministic 'torch' because fla-core's Triton kernel requires bf16/fp16
        and strict-fla clients reject an fp32+fla assignment. Otherwise, when every member
        natively supports 'fla' (fla-core Triton), the pool runs 'fla'; if any member only
        supports pure-PyTorch ('torch' or absent), every member is aligned on deterministic
        'torch' so mandatory cross-check compares identical math.
        """
        if self.model_version != "v1.7":
            return None
        ac = (target_autocast or pool.get("target_autocast") or "").strip().lower()
        if not ac:
            try:
                ac = str(self.target_autocast(pool) or "").strip().lower()
            except Exception:
                ac = ""
        if ac == "fp32":
            return "torch"
        kernels = []
        hw_sig = pool.get("hardware_sig") or ()
        sig_kernel = str(hw_sig[9]).strip().lower() if len(hw_sig) >= 10 else ""
        for c in pool.get("clients", []):
            hw = self.hardware.get(c)
            if hw is not None:
                k = str(hw.get("deltanet_kernel") or "").strip().lower()
            else:
                # Member restored across a restart before re-polling: recover its kernel
                # from the persisted 10-tuple pool hardware_sig rather than silently downgrading.
                k = sig_kernel
            kernels.append(k if k in ("fla", "torch") else "torch")
        if kernels and all(k == "fla" for k in kernels):
            return "fla"
        return "torch"
