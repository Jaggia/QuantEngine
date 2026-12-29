import pandas as pd
from src.signals.strategy import SignalStrategy


class MockStrategy(SignalStrategy):
    def __init__(self, df: pd.DataFrame, signals: pd.Series):
        self._df = df
        self._signals = signals

    def compute_indicators(self, df, config):
        return self._df

    def generate_signals(self, df, config):
        return self._signals


import pytest


@pytest.fixture(autouse=True, scope="session")
def synthetic_provenance(tmp_path_factory):
    """Generate test-only metadata. Never mark user datasets eligible."""
    from src.results import provenance as p

    root = tmp_path_factory.mktemp("synthetic")
    for name, source, opt in [
        ("db_equities_v1", "databento", None),
        ("alpaca_equities_v1", "alpaca", None),
        ("tv_equities_v1", "tradingview", None),
        ("db_thetadata_v1", "databento", "thetadata"),
        ("db_options_v1", "databento", "thetadata"),
    ]:
        ok = name != "db_options_v1"
        datasets = []
        for kind, loader, path in [
            ("equities", source, p._SOURCE_PATHS[source][1].format(symbol="QQQ")),
            ("options", opt, p._OPTIONS_PATHS["thetadata"][1].format(symbol="QQQ")),
        ]:
            if not loader:
                continue
            dataset = dict(
                kind=kind,
                path=path,
                loader=loader,
                coverage=dict(start=None, end=None, basis="generated"),
                audit_evidence=["tests/conftest.py"],
            )
            dataset["fingerprint"] = p.sha256(p.canonical_json(dataset))
            datasets.append(dataset)
        doc = dict(
            schema_version=1,
            id=name,
            source=p._SOURCE_ALIASES.get(source, source),
            description="Synthetic test fixture",
            options_loader_source=opt,
            eligible=ok,
            reasons=[] if ok else ["synthetic restriction"],
            datasets=datasets,
            note="Test generation shares paths with db_thetadata_v1",
        )
        (root / (name + ".json")).write_bytes(p.canonical_json(doc))
    with pytest.MonkeyPatch.context() as patch:
        patch.setattr(p, "DEFAULT_MANIFESTS_DIR", root)
        yield
