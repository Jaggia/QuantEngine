from pathlib import Path


def resolve_underlying(config: dict) -> str:
    """Use the strategy symbol, falling back to the equity cache layout."""
    strategy = config.get("strategy", {})
    symbol = strategy.get("underlying") or strategy.get("symbol")
    if symbol:
        return symbol
    data = config.get("data", {})
    source = data.get("data_source", "databento")
    if source in ("tv", "tradingview"):
        key = "tv_equities_dir"
    elif source in ("thetadata", "theta", "td"):
        key = "thetadata_equities_dir"
    elif source == "alpaca":
        key = "equities_dir"
    else:
        key = "databento_equities_dir"
    path = data.get(key)
    return (Path(path).parent.name if path else None) or "QQQ"
