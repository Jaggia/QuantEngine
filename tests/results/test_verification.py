import logging

import pytest

logger = logging.getLogger(__name__)


def test_verify_run_detects_one_byte_tamper(api, publisher, request_doc, write_raw):
    verify = api("verification")
    writer = publisher()
    manifest = writer.publish(request_doc, write_raw)
    assert verify.verify_run(writer.catalog, manifest.run_id) == {
        "ok": True,
        "errors": [],
        "drift": {},
    }
    bundle = writer.catalog.relative_path(
        writer.catalog.get_run(manifest.run_id)["artifact_dir"]
    )
    trades = bundle / "backtest.csv"
    trades.write_bytes(trades.read_bytes().replace(b",10,10", b",11,10", 1))
    result = verify.verify_run(writer.catalog, manifest.run_id)
    assert not result["ok"]
    assert any("backtest.csv" in error for error in result["errors"])
    assert result["drift"]["metrics.total_pnl"] == {"stored": 14.0, "recomputed": 15.0}
    assert verify.verify_all(writer.catalog.root)["failed"] == 1


@pytest.mark.parametrize(
    "name",
    ["equity_data.csv", "price_data.csv", "metrics.json", "config.yaml", "report.md"],
)
def test_verify_run_detects_one_byte_tamper_in_each_artifact(
    api, publisher, request_doc, write_raw, name
):
    verify = api("verification")
    writer = publisher()
    manifest = writer.publish(request_doc, write_raw)
    assert verify.verify_run(writer.catalog, manifest.run_id)["ok"]
    file = (
        writer.catalog.relative_path(
            writer.catalog.get_run(manifest.run_id)["artifact_dir"]
        )
        / name
    )
    payload = file.read_bytes()
    flipped = bytes([payload[-1] ^ 1]) + payload[1:]
    assert flipped != payload
    file.write_bytes(flipped)
    result = verify.verify_run(writer.catalog, manifest.run_id)
    assert not result["ok"]
    assert any(name in error for error in result["errors"]), result["errors"]


def test_verify_run_detects_extra_and_missing_artifacts(
    api, publisher, request_doc, write_raw
):
    verify = api("verification")
    writer = publisher()
    manifest = writer.publish(request_doc, write_raw)
    catalog = writer.catalog
    bundle = catalog.relative_path(catalog.get_run(manifest.run_id)["artifact_dir"])

    (bundle / "notes.txt").write_text("smuggled")
    result = verify.verify_run(catalog, manifest.run_id)
    assert not result["ok"]
    assert any("notes.txt" in error for error in result["errors"])
    (bundle / "notes.txt").unlink()

    (bundle / "backtest.csv").unlink()
    result = verify.verify_run(catalog, manifest.run_id)
    assert not result["ok"]
    assert any(
        "backtest.csv" in error and "missing" in error for error in result["errors"]
    )
    assert verify.verify_all(catalog.root)["failed"] == 1
