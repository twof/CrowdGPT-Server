"""Where each parameter sits in the flat weight buffer, and how it is initialised."""
import math

from crowdgpt_server.model.presets import is_v17_config


def v17_effective_layers(cfg: dict) -> int:
    if cfg.get("effectiveLayers"):
        return int(cfg["effectiveLayers"])
    n_entry = int(cfg.get("numEntryLayers", 6))
    n_core = int(cfg.get("numCoreLayers", 8))
    n_exit = int(cfg.get("numExitLayers", 6))
    n_loops = int(cfg.get("numLoops", 2))
    return n_entry + n_core * n_loops + n_exit


def v17_param_layout(cfg: dict):
    """Exact flat parameter walk matching HF CrowdV17ForCausalLM.core_named_parameters().

    Returns list of ``(offset, numel, kind, value)`` where:
      - ``kind == "rand"``     : N(0, 0.02)
      - ``kind == "res"``      : N(0, 0.02 / sqrt(2 * effective_layers))
      - ``kind == "eng_proj"`` : N(0, 0.01)  (gain 0.5 relative to 0.02)
      - ``kind == "const"``    : filled uniformly with ``value``
    """
    d = int(cfg["dim"])
    h = int(cfg.get("mlpHidden", 4352))
    hd = int(cfg["headDim"])
    nh = int(cfg["nHeads"])
    nkv = int(cfg["nKvHeads"])
    n_entry = int(cfg.get("numEntryLayers", 6))
    n_core = int(cfg.get("numCoreLayers", 8))
    n_exit = int(cfg.get("numExitLayers", 6))
    max_loops = int(cfg.get("maxLoops", 3))
    use_film = bool(cfg.get("useLoopFilm", True))
    use_vres = bool(cfg.get("useValueResidual", True))
    qk_norm = bool(cfg.get("qkNorm", True))
    use_dn = bool(cfg.get("useDeltanet", True))
    dn_every = int(cfg.get("deltanetFullEvery", 4))
    eng_buckets = int(cfg.get("engramBuckets", 683593))
    eng_dim = int(cfg.get("engramDim", 512))

    out = []
    off = 0

    def _add(n: int, kind: str, val: float = 0.0):
        nonlocal off
        out.append((off, n, kind, val))
        off += n

    # 1. embed_tokens.weight (strictly index 0 for wte momentum decoupling & embShared)
    _add(int(cfg["vocabSize"]) * d, "rand")

    def _add_block(is_core: bool, is_dn: bool, accept_vres: bool):
        if is_core and use_film:
            _add(max_loops * d, "const", 0.0)        # loop_film_attn
            _add(max_loops * d, "const", 0.0)        # loop_film_mlp
        if (not is_dn) and use_vres and accept_vres:
            _add(1, "const", 0.5)                    # v_res_alpha
        _add(d, "const", 1.0)                        # norm1.weight
        _add(d, "const", 1.0)                        # norm2.weight
        qkv_d = nh * hd
        if is_dn:
            _add(qkv_d * d, "rand")                  # deltanet.q_proj.weight
            _add(qkv_d * d, "rand")                  # deltanet.k_proj.weight
            _add(qkv_d * d, "rand")                  # deltanet.v_proj.weight
            _add(qkv_d * d, "rand")                  # deltanet.g_proj.weight
            _add(nh * d, "rand")                     # deltanet.alpha_proj.weight
            _add(nh, "const", 2.8)                   # deltanet.alpha_proj.bias
            _add(nh * d, "rand")                     # deltanet.beta_proj.weight
            _add(nh, "const", -1.6)                  # deltanet.beta_proj.bias
            _add(hd, "const", 1.0)                   # deltanet.o_norm.weight
            _add(d * qkv_d, "res")                   # deltanet.proj.weight
        else:
            _add(qkv_d * d, "rand")                  # q_proj.weight
            _add((nkv * hd) * d, "rand")             # k_proj.weight
            _add((nkv * hd) * d, "rand")             # v_proj.weight
            _add(d * qkv_d, "res")                   # o_proj.weight
            if qk_norm:
                _add(hd, "const", 1.0)               # q_norm.weight
                _add(hd, "const", 1.0)               # k_norm.weight
        _add(h * d, "rand")                          # gate_proj.weight
        _add(h * d, "rand")                          # up_proj.weight
        _add(d * h, "res")                           # down_proj.weight

    # 2. entry_blocks, core_blocks, exit_blocks
    for i in range(n_entry):
        _add_block(False, False, i > 0)
    for i in range(n_core):
        is_dn = use_dn and ((i + 1) % dn_every != 0)
        _add_block(True, is_dn, True)
    for _ in range(n_exit):
        _add_block(False, False, True)

    # 3. loop_cond
    _add(max_loops * d, "const", 0.0)                # loop_cond.loop_emb
    _add(max_loops, "const", 0.8)                    # loop_cond.loop_alpha
    _add(d, "const", 1.0)                            # loop_cond.loop_norm.weight

    # 4. final RMSNorm
    _add(d, "const", 1.0)                            # norm.weight

    # 5. mtp_head
    _add(d, "const", 1.0)                            # mtp_head.norm_h.weight
    _add(d, "const", 1.0)                            # mtp_head.norm_e.weight
    _add(d * (2 * d), "rand")                        # mtp_head.proj.weight
    _add(d, "const", 1.0)                            # mtp_head.out_norm.weight

    # 6. engram core projections (engram.table lives separately in engram_bf16)
    if eng_buckets > 0:
        _add(1, "const", 0.0)                        # engram.gate
        _add(eng_dim, "const", 1.0)                  # engram.norm.weight
        _add(d * eng_dim, "eng_proj", 0.5)           # engram.proj.weight (std=0.01)

    if not cfg.get("weightTying", True):
        _add(int(cfg["vocabSize"]) * d, "rand")      # untied lm_head.weight
    return out


def calculate_model_size(cfg: dict) -> int:
    if is_v17_config(cfg):
        layout = v17_param_layout(cfg)
        return (layout[-1][0] + layout[-1][1]) if layout else 0
    size = cfg["vocabSize"] * cfg["dim"]
    for _ in range(cfg["nLayers"]):
        d = cfg["dim"]
        size += d * 2 + d * (cfg["nHeads"] * cfg["headDim"]) + d * (cfg["nKvHeads"] * cfg["headDim"]) * 2 + d * d + d * 2
        mlp_hidden = cfg.get("mlpHidden", 4 * d)
        size += d * mlp_hidden * 2 + mlp_hidden * d
    size += cfg["dim"] * 2
    if not cfg.get("weightTying", False): size += cfg["dim"] * cfg["vocabSize"]
    return size


def flat_ln_slices(cfg: dict):
    """(offset, numel, fill) of every constant-initialized norm/gate/bias slice in flat weights.

    For SotaGPT: LayerNorm weight=1.0 / bias=0.0 in client `named_parameters()` order.
    For CrowdV17: RMSNorm weights=1.0, zero-filled FiLM/loop_emb/engram.gate, plus exact
    constant biases/gates (`v_res_alpha=0.5`, `alpha_proj.bias=2.8`, `beta_proj.bias=-1.6`,
    `loop_alpha=0.8`).
    """
    if is_v17_config(cfg):
        return [(off, n, val) for off, n, kind, val in v17_param_layout(cfg) if kind == "const"]
    d = cfg["dim"]; h = cfg.get("mlpHidden", 4 * d)
    hd = cfg["headDim"]; nh = cfg["nHeads"]; nkv = cfg["nKvHeads"]
    out = []
    off = cfg["vocabSize"] * d
    for _ in range(cfg["nLayers"]):
        out.append((off, d, 1.0)); off += d          # ln1.weight
        out.append((off, d, 0.0)); off += d          # ln1.bias
        off += d * nh * hd + d * nkv * hd * 2 + d * d
        out.append((off, d, 1.0)); off += d          # ln2.weight
        out.append((off, d, 0.0)); off += d          # ln2.bias
        off += d * h * 2 + h * d
    out.append((off, d, 1.0)); off += d              # ln.weight
    out.append((off, d, 0.0)); off += d              # ln.bias
    assert off == calculate_model_size(cfg), (off, calculate_model_size(cfg))
    return out


def flat_residual_out_slices(cfg: dict):
    """(offset, numel) of the projections that write back into the residual stream.

    Same walk as flat_ln_slices, returning attention out-proj (`wo` / `o_proj` / `deltanet.proj`)
    and MLP out-proj (`w3` / `down_proj`) scaled by `1/sqrt(2*effective_layers)`.
    """
    if is_v17_config(cfg):
        return [(off, n) for off, n, kind, _ in v17_param_layout(cfg) if kind == "res"]
    d = cfg["dim"]; h = cfg.get("mlpHidden", 4 * d)
    hd = cfg["headDim"]; nh = cfg["nHeads"]; nkv = cfg["nKvHeads"]
    out = []
    off = cfg["vocabSize"] * d
    for _ in range(cfg["nLayers"]):
        off += d + d                       # ln1.weight, ln1.bias
        off += d * nh * hd + d * nkv * hd * 2      # q, k, v
        out.append((off, d * d)); off += d * d     # o
        off += d + d                       # ln2.weight, ln2.bias
        off += d * h * 2                   # w1, w2
        out.append((off, h * d)); off += h * d     # w3
    # the walk stops before the final ln.weight/ln.bias, which flat_ln_slices covers
    assert off + 2 * d == calculate_model_size(cfg), (off, calculate_model_size(cfg))
    assert len(out) == 2 * cfg["nLayers"]
    return out


def flat_extra_scaled_slices(cfg: dict):
    """(offset, numel, gain) of non-residual projections with custom init std (e.g. v1.7 engram.proj std=0.01)."""
    if is_v17_config(cfg):
        return [(off, n, val) for off, n, kind, val in v17_param_layout(cfg) if kind == "eng_proj"]
    return []


def residual_init_gain(cfg: dict) -> float:
    """1/sqrt(2*effective_layers): the residual-output scale that keeps ||x|| flat across depth."""
    eff_layers = v17_effective_layers(cfg) if is_v17_config(cfg) else cfg["nLayers"]
    return 1.0 / math.sqrt(2.0 * max(1, eff_layers))
