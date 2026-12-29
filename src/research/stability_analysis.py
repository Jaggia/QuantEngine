import os
from dataclasses import dataclass, field
from typing import Optional

import numpy as np
import pandas as pd
import math

from scipy.stats import ks_2samp
from scipy.stats import t as stats_t


def _kl_divergence(p: np.ndarray, q: np.ndarray, bins: int = 30) -> float:
    """Approximate KL(P || Q) in nats from binned probabilities.

    Half a count is added to every bin so an empty one stays finite.
    """
    combined = np.concatenate([p, q])
    edges = np.linspace(combined.min(), combined.max(), bins + 1)
    p_hist = np.histogram(p, bins=edges)[0] + 0.5
    q_hist = np.histogram(q, bins=edges)[0] + 0.5
    p_prob, q_prob = p_hist / p_hist.sum(), q_hist / q_hist.sum()
    return float(np.sum(p_prob * np.log(p_prob / q_prob)))


def _metrics(df: pd.DataFrame) -> dict:
    """Compute standard per-period metrics from a trade log."""
    n = len(df)
    if n == 0:
        return dict(n=0, wr=0.0, ev=0.0, total=0.0, pf=0.0, avg_win=0.0, avg_loss=0.0)

    wins = df["pnl"][df["pnl"] > 0]
    losses = df["pnl"][df["pnl"] < 0]
    wr = float((df["pnl"] > 0).mean()) * 100
    ev = float(df["pnl_pct"].mean()) if "pnl_pct" in df.columns else 0.0
    total = float(df["pnl"].sum())
    pf = float(wins.sum() / abs(losses.sum())) if len(losses) > 0 else float("inf")
    avg_win = float(wins.mean()) if len(wins) > 0 else 0.0
    avg_loss = float(losses.mean()) if len(losses) > 0 else 0.0
    return dict(
        n=n, wr=wr, ev=ev, total=total, pf=pf, avg_win=avg_win, avg_loss=avg_loss
    )


def _equivalence_verdict(a, b, alpha: float = 0.05, margin_frac: float = 0.5):
    """Decide stability by EQUIVALENCE, not by failure to reject.

    Builds a Welch confidence interval for ``mean(b) - mean(a)`` and compares
    it to an equivalence margin (a fraction of the mean absolute P&L of the
    reference period):

      * CI entirely inside (-margin, +margin) -> True   (equivalent)
      * CI entirely below -margin             -> False  (degraded)
      * otherwise                             -> None   (inconclusive)

    Power-awareness is structural: a small sample gives a wide CI, which can
    never sit inside the margin, so an underpowered comparison returns None
    instead of silently passing.

    Returns (verdict, mean_delta, ci_low, ci_high, margin).
    """
    a = np.asarray(a, dtype=float)
    b = np.asarray(b, dtype=float)
    n_a, n_b = len(a), len(b)
    if n_a < 2 or n_b < 2:
        return None, 0.0, 0.0, 0.0, 0.0

    mean_a, mean_b = float(np.mean(a)), float(np.mean(b))
    delta = mean_b - mean_a

    var_a = float(np.var(a, ddof=1))
    var_b = float(np.var(b, ddof=1))
    se = math.sqrt(var_a / n_a + var_b / n_b)

    margin = margin_frac * float(np.mean(np.abs(a))) if n_a else 0.0
    if margin <= 0 or se <= 0:
        return None, delta, delta, delta, margin

    df_num = (var_a / n_a + var_b / n_b) ** 2
    df_den = ((var_a / n_a) ** 2 / (n_a - 1)) + ((var_b / n_b) ** 2 / (n_b - 1))
    df = df_num / df_den if df_den > 0 else min(n_a, n_b) - 1
    crit = stats_t.ppf(1 - alpha / 2, df) if df > 0 else float("inf")

    ci_low = delta - crit * se
    ci_high = delta + crit * se

    if ci_low > -margin and ci_high < margin:
        verdict = True
    elif ci_high < -margin:
        verdict = False
    else:
        verdict = None
    return verdict, delta, ci_low, ci_high, margin


@dataclass
class PeriodMetrics:
    label: str
    n: int = 0
    wr: float = 0.0
    ev: float = 0.0
    total: float = 0.0
    pf: float = 0.0
    avg_win: float = 0.0
    avg_loss: float = 0.0


@dataclass
class ComparisonResult:
    label_a: str
    label_b: str
    n_a: int
    n_b: int
    ks_stat: float
    ks_p: float
    kl_div: float

    stable: Optional[bool] = None
    mean_delta: float = 0.0
    ci_low: float = 0.0
    ci_high: float = 0.0
    margin: float = 0.0


@dataclass
class StabilityReport:
    tag: str
    is_metrics: PeriodMetrics = field(default_factory=lambda: PeriodMetrics("IS"))
    oos_metrics: PeriodMetrics = field(default_factory=lambda: PeriodMetrics("OOS"))
    is_yearly: list[PeriodMetrics] = field(default_factory=list)
    comparisons: list[ComparisonResult] = field(default_factory=list)

    @property
    def is_oos_stable(self) -> Optional[bool]:
        """IS ↔ OOS stability: True equivalent, False degraded, None unknown."""
        for c in self.comparisons:
            if c.label_a == "IS" and c.label_b == "OOS":
                return c.stable
        return None

    @property
    def stability_score(self) -> float:
        """Composite score: avg KS p-value / (1 + avg KL divergence)."""
        if not self.comparisons:
            return 0.0
        avg_ks = np.mean([c.ks_p for c in self.comparisons])
        avg_kl = np.mean([c.kl_div for c in self.comparisons])
        return float(avg_ks / (1 + avg_kl))

    def summary(self) -> str:
        lines = []
        lines.append(f"{'=' * 80}")
        lines.append(f"📊 {self.tag}")
        lines.append(f"{'─' * 80}")

        lines.append(
            f"  {'Period':<10} {'N':>5} {'WR':>6} {'EV%':>7} {'Total$':>9} {'PF':>6} {'AvgWin':>8} {'AvgLoss':>9}"
        )
        for ym in self.is_yearly:
            lines.append(
                f"  {ym.label:<10} {ym.n:>5} {ym.wr:>5.1f}% {ym.ev:>6.2f}% "
                f"{ym.total:>+9.1f} {ym.pf:>6.2f} {ym.avg_win:>+8.1f} {ym.avg_loss:>+9.1f}"
            )

        for m in [self.is_metrics, self.oos_metrics]:
            lines.append(
                f"  {m.label:<10} {m.n:>5} {m.wr:>5.1f}% {m.ev:>6.2f}% "
                f"{m.total:>+9.1f} {m.pf:>6.2f}"
            )

        lines.append("")
        for c in self.comparisons:
            flag = {True: "✓", False: "✗"}.get(c.stable, "?")
            lines.append(
                f"  {c.label_a}↔{c.label_b}: KS p={c.ks_p:.4f} KL={c.kl_div:.3f} {flag}"
            )

        lines.append(
            f"  Stability score: {self.stability_score:.3f}  "
            f"IS↔OOS stable: {self.is_oos_stable}"
        )
        lines.append(f"{'=' * 80}")
        return "\n".join(lines)


class StabilityAnalyzer:
    """Run IS/OOS stability analysis on backtest results."""

    def __init__(self, results_dir: str):
        self.results_dir = os.path.expanduser(results_dir)

    @staticmethod
    def _load(path: str) -> Optional[pd.DataFrame]:
        if not os.path.exists(path):
            return None
        df = pd.read_csv(path)
        if "entry_time" in df.columns:
            df["entry_time"] = pd.to_datetime(df["entry_time"], utc=True)
        if "pnl" in df.columns:
            df["pnl"] = pd.to_numeric(df["pnl"], errors="coerce")
        if "pnl_pct" in df.columns:
            df["pnl_pct"] = pd.to_numeric(df["pnl_pct"], errors="coerce")
        return df

    def _find_run_dir(self, tag: str) -> Optional[str]:
        """Find the run directory matching *tag* (substring match)."""
        if not os.path.exists(self.results_dir):
            return None
        for d in sorted(os.listdir(self.results_dir)):
            if tag in d:
                return os.path.join(self.results_dir, d)
        return None

    def run(
        self,
        tag: str,
        years: Optional[list[int]] = None,
    ) -> StabilityReport:
        if years is None:
            years = [2023, 2024, 2025]

        run_dir = self._find_run_dir(tag)
        report = StabilityReport(tag=tag)

        if run_dir is None:
            return report

        is_df = self._load(os.path.join(run_dir, "options/5min/backtest_IS.csv"))
        oos_df = self._load(os.path.join(run_dir, "options/5min/backtest.csv"))

        if is_df is None or oos_df is None:
            oos_df = self._load(os.path.join(run_dir, "options/5min/backtest.csv"))
            if oos_df is None:
                return report
            report.oos_metrics = PeriodMetrics("OOS", **_metrics(oos_df))
            return report

        report.is_metrics = PeriodMetrics("IS Total", **_metrics(is_df))

        if "entry_time" in is_df.columns:
            for yr in years:
                yr_df = is_df[is_df["entry_time"].dt.year == yr]
                m = _metrics(yr_df)
                report.is_yearly.append(PeriodMetrics(str(yr), **m))

        report.oos_metrics = PeriodMetrics("OOS", **_metrics(oos_df))

        is_pnl = is_df["pnl"].dropna().values
        oos_pnl = oos_df["pnl"].dropna().values

        if len(is_pnl) >= 10 and len(oos_pnl) >= 10:
            ks_stat, ks_p = ks_2samp(is_pnl, oos_pnl)
            kl = _kl_divergence(is_pnl, oos_pnl)
            report.comparisons.append(
                ComparisonResult(
                    "IS",
                    "OOS",
                    len(is_pnl),
                    len(oos_pnl),
                    ks_stat,
                    ks_p,
                    kl,
                    *_equivalence_verdict(is_pnl, oos_pnl),
                )
            )

        if "entry_time" in is_df.columns:
            year_data = {}
            for yr in years:
                yr_df = is_df[is_df["entry_time"].dt.year == yr]
                if len(yr_df) >= 10:
                    year_data[str(yr)] = yr_df["pnl"].dropna().values

            yr_labels = sorted(year_data.keys())
            for i in range(len(yr_labels)):
                for j in range(i + 1, len(yr_labels)):
                    a, b = yr_labels[i], yr_labels[j]
                    d_a, d_b = year_data[a], year_data[b]
                    ks_stat, ks_p = ks_2samp(d_a, d_b)
                    kl = _kl_divergence(d_a, d_b)
                    report.comparisons.append(
                        ComparisonResult(
                            f"IS:{a}",
                            f"IS:{b}",
                            len(d_a),
                            len(d_b),
                            ks_stat,
                            ks_p,
                            kl,
                            *_equivalence_verdict(d_a, d_b),
                        )
                    )

        return report

    def run_all(self, tags: Optional[list[str]] = None) -> list[StabilityReport]:
        """Run analysis on all strategies, or a filtered list.

        Returns results sorted by OOS total profit (descending).
        """
        if tags is None:
            tags = []
            if os.path.exists(self.results_dir):
                for d in sorted(os.listdir(self.results_dir)):
                    is_path = os.path.join(
                        self.results_dir, d, "options/5min/backtest_IS.csv"
                    )
                    if os.path.exists(is_path):
                        tags.append(d)

        reports = [self.run(t) for t in tags]
        reports.sort(key=lambda r: r.oos_metrics.total, reverse=True)
        return reports

    def leaderboard(self, reports: Optional[list[StabilityReport]] = None) -> str:
        """Print a compact leaderboard table."""
        if reports is None:
            reports = self.run_all()

        hdr = (
            f"{'Strategy':<45} {'IS_N':>5} {'OOS_N':>5} │ "
            f"{'IS_WR':>5} {'OOS_WR':>6} │ "
            f"{'IS_PF':>5} {'OOS_PF':>6} │ "
            f"{'IS_$':>7} {'OOS_$':>8} │ "
            f"{'KS_p':>6} {'Stable':>7}"
        )
        lines = [
            "⚠️  Leaderboard ranks by OOS P/L — descriptive monitoring of already-",
            "    deployed strategies, NOT parameter selection.",
            hdr,
            "═" * len(hdr),
        ]

        for r in reports:
            is_oos_ks = 0.0
            is_oos_stable = None
            for c in r.comparisons:
                if c.label_a == "IS" and c.label_b == "OOS":
                    is_oos_ks = c.ks_p
                    is_oos_stable = c.stable

            flag = {True: "✓", False: "✗"}.get(is_oos_stable, "?")
            lines.append(
                f"{r.tag[:45]:<45} "
                f"{r.is_metrics.n:>5} {r.oos_metrics.n:>5} │ "
                f"{r.is_metrics.wr:>4.0f}% {r.oos_metrics.wr:>5.0f}% │ "
                f"{r.is_metrics.pf:>5.2f} {r.oos_metrics.pf:>6.2f} │ "
                f"{r.is_metrics.total:>+7.0f} {r.oos_metrics.total:>+8.0f} │ "
                f"{is_oos_ks:>6.3f} {flag:>7}"
            )

        lines.append("")
        lines.append("KS p > 0.05 → distributions NOT significantly different (STABLE)")
        lines.append("KS p < 0.05 → distributions shifted (UNSTABLE)")
        return "\n".join(lines)
