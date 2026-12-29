import yaml


def load_config(path: str) -> dict:
    with open(path, encoding="utf8") as stream:
        config = yaml.safe_load(stream)
    if not isinstance(config, dict) or not config:
        raise ValueError(f"Expected a nonempty config mapping in {path}")
    return config


def validate_config(config: dict) -> None:
    """Validate that the configuration contains all required keys.

    Raises ValueError if critical keys are missing.
    """
    if "strategy" not in config:
        raise ValueError("Config missing 'strategy' section")
    if "exits" not in config:
        raise ValueError("Config missing 'exits' section")

    exits = config["exits"]
    if "profit_target_pct" not in exits:
        raise ValueError("Config missing 'exits.profit_target_pct'")
    if "stop_loss_pct" not in exits:
        raise ValueError("Config missing 'exits.stop_loss_pct'")

    strat = config["strategy"]
    trade_mode = strat.get("trade_mode")
    if not trade_mode:
        raise ValueError("Config missing 'strategy.trade_mode'")

    if trade_mode == "options":
        if "options" not in config:
            raise ValueError("trade_mode is 'options' but 'options' section is missing")

    from src.utils.config_schema import validate_config as validate_schema

    validate_schema(config)
