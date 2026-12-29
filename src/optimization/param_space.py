PARAM_SPACE = {
    "profit_target_pct": (float, 1, 50, 10),
    "stop_loss_pct": (float, 1, 50, 10),
}
N_DIMS = len(PARAM_SPACE)
PARAM_NAMES = list(PARAM_SPACE.keys())


BOUNDS = [PARAM_SPACE[k][1:3] for k in PARAM_NAMES]


def params_from_config(cfg):
    return {k: cfg["exits"][k] for k in PARAM_NAMES}


def decode_genome(genome: list) -> dict:
    """Convert flat float list (deap individual) → parameter dict."""
    params = {}
    for i, key in enumerate(PARAM_NAMES):
        ptype, lo, hi, _default = PARAM_SPACE[key]
        val = genome[i]
        if ptype is int:
            params[key] = max(lo, min(hi, int(round(val))))
        else:
            params[key] = max(lo, min(hi, float(val)))
    return params


def encode_defaults() -> list:
    """PARAM_SPACE table defaults as genome (for seeding initial population)."""
    return [float(PARAM_SPACE[k][3]) for k in PARAM_NAMES]


def encode_from_params(params: dict) -> list:
    """Explicit param dict → genome (clamped to PARAM_SPACE bounds).

    Used to seed the GA population with the config's actual current params —
    encode_defaults() only knows the table defaults, which drift from real
    strategy configs.
    """
    genome = []
    for i, key in enumerate(PARAM_NAMES):
        ptype, lo, hi, _default = PARAM_SPACE[key]
        val = params[key]
        if ptype is int:
            val = max(lo, min(hi, int(round(val))))
        else:
            val = max(lo, min(hi, float(val)))
        genome.append(float(val))
    return genome
