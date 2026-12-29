import copy


from src.utils.config_schema import validate_config


def deep_merge(base: dict, override: dict) -> dict:
    """Recursively merge override into base (override wins).

    - Nested dicts recurse (both must be dict).
    - Lists, scalars, and type mismatches: override fully replaces base.
    - Mutates base in-place AND returns it (caller passes a fresh deepcopy).
    """
    for key, val in override.items():
        if key in base and isinstance(base[key], dict) and isinstance(val, dict):
            deep_merge(base[key], val)
        else:
            base[key] = copy.deepcopy(val)
    return base


def build_strategy_configs(config: dict, validate: bool = True) -> list[dict]:
    strategy_defs = config.get("strategies", []) or []
    configs = []
    for sd in strategy_defs:
        enabled = sd.get("enabled", True)
        if not isinstance(enabled, bool):
            raise ValueError(
                f"strategies[].enabled must be a plain bool, got "
                f"{type(enabled).__name__} {enabled!r}"
            )
        if not enabled:
            continue
        cfg = copy.deepcopy(config)
        cfg.pop("strategies", None)

        sd = {k: v for k, v in sd.items() if k != "enabled"}
        deep_merge(cfg, sd)
        if validate:
            cfg = validate_config(cfg).model_dump(exclude_none=True)
        configs.append(cfg)
    return configs
