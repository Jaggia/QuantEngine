import argparse
import logging
import math
import os
import shutil
import sys
from pathlib import Path
from tempfile import TemporaryDirectory

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import pandas as pd
import yaml

from src.utils.logging_config import setup_logging
from src.analysis.metrics import collapse_scale_out_legs
from src.results.catalog import ResultsCatalog
from src.results.manifest import validate_id
from src.analysis.monte_carlo import run_monte_carlo, run_sizing_validation

logger = logging.getLogger(__name__)


def parse_args():
    parser = argparse.ArgumentParser(
        description="Monte Carlo simulation on a backtest results folder."
    )
    parser.add_argument(
        "run",
        help="Catalog run ID or directory containing backtest.csv and config.yaml",
    )
    parser.add_argument(
        "--results-root",
        type=Path,
        default=Path(
            os.environ.get(
                "QUANTENGINE_RESULTS_ROOT", Path(__file__).resolve().parents[1]
            )
        )
        / "results",
    )
    parser.add_argument(
        "--n",
        type=int,
        default=1000,
        metavar="N_SIM",
        help="Number of simulations (default: 1000)",
    )
    parser.add_argument(
        "--seed", type=int, default=42, help="Random seed (default: 42)"
    )
    parser.add_argument(
        "--sizing-tolerance",
        type=float,
        default=None,
        metavar="PCT",
        help="Run sizing validation: max P95 drawdown as %% of capital (e.g. 10 = 10%%). Omit to skip.",
    )
    parser.add_argument(
        "--sizing-max-contracts",
        type=int,
        default=20,
        metavar="N",
        help="Upper bound for contract sweep (default: 20).",
    )
    return parser.parse_args()


def _source(run, root):
    """Return ``(source, destination, owning_root)``.

    The owning root is inferred from the bundle's own location (``<root>/artifacts/<date>/<run>``)
    rather than taken from ``--results-root``: an external artifact directory passed as the sole
    positional argument is validated against, and writes under, the tree that owns it.
    """
    path = Path(run)
    if path.is_dir():
        path = path.resolve()
        if (path / "manifest.json").is_file():
            identifier = validate_id(path.name)
            root = path.parents[2] if path.parent.parent.name == "artifacts" else root
            return path, root / "derived" / identifier, root

        return path, path, root
    validate_id(run)
    catalog = ResultsCatalog(root)
    row = catalog.get_run(run)
    if not row or not row["artifact_dir"]:
        raise ValueError(f"No published artifact directory for run {run}")
    return (
        catalog.relative_path(row["artifact_dir"]),
        catalog.root / "derived" / run,
        catalog.root,
    )


def _validate_destination(destination, source, root):
    """The destination must be <owning-root>/derived/<validated-run-id>: check before any write."""
    expected_parent = Path(root).resolve() / "derived"
    if (
        Path(destination).resolve().parent != expected_parent
        or not Path(destination).name
    ):
        raise ValueError(
            f"Monte Carlo destination must be under {expected_parent}/<run_id>: {destination}"
        )
    validate_id(Path(destination).name)
    if Path(destination).resolve() == Path(source).resolve():
        raise ValueError(
            f"Monte Carlo destination must differ from the source bundle: {destination}"
        )


def _simulate(directory, config, args):
    run_monte_carlo(str(directory), config, n_simulations=args.n, seed=args.seed)
    if args.sizing_tolerance is not None:
        run_sizing_validation(
            str(directory),
            config,
            n_simulations=args.n,
            seed=args.seed,
            sizing_tolerance_pct=args.sizing_tolerance,
            max_contracts=args.sizing_max_contracts,
        )


def main():
    args = parse_args()
    if (
        args.n < 1
        or args.sizing_max_contracts < 1
        or (
            args.sizing_tolerance is not None
            and (not math.isfinite(args.sizing_tolerance) or args.sizing_tolerance <= 0)
        )
    ):
        raise ValueError("Simulation counts and sizing limits must be positive")
    source, destination, root = _source(args.run, args.results_root)
    trade_file = source / "backtest.csv"
    config = yaml.safe_load((source / "config.yaml").read_bytes())
    if len(collapse_scale_out_legs(pd.read_csv(trade_file))) < 5:
        raise ValueError("Monte Carlo requires at least five independent entries")
    if destination == source:
        _simulate(source, config, args)
        return
    _validate_destination(destination, source, root)
    with TemporaryDirectory() as scratch:
        stage = Path(scratch)
        shutil.copyfile(trade_file, stage / trade_file.name)
        _simulate(stage, config, args)
        shutil.copytree(
            stage / "monte_carlo", destination / "monte_carlo", dirs_exist_ok=True
        )
    logger.info("Monte Carlo output saved to %s", destination / "monte_carlo")


def cli():
    """Process entry: a refusal or failure exits 1 with a logged error, never a traceback."""
    setup_logging()
    try:
        main()
    except KeyboardInterrupt:
        logger.error("Interrupted by user.")
        sys.exit(1)
    except Exception as exc:
        logger.error("%s", exc)
        sys.exit(1)


if __name__ == "__main__":
    cli()
