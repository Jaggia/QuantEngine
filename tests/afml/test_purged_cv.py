import numpy as np
import pandas as pd

from src.afml.purged_cv import purged_kfold


def test_purged_kfold_removes_interval_that_spans_entire_test_window():
    starts = pd.date_range("2025-01-01", periods=6, freq="D")
    ends = pd.Series(
        [
            starts[5],
            starts[1],
            starts[2],
            starts[3],
            starts[4],
            starts[5],
        ],
        index=starts,
    )

    train_idx, test_idx = list(purged_kfold(3, t1=ends, embargo_pct=0.0))[1]

    assert np.array_equal(test_idx, np.array([2, 3]))
    assert 0 not in train_idx


def test_purged_kfold_keeps_interval_strictly_after_test_window():
    starts = pd.date_range("2025-01-01", periods=6, freq="D")
    ends = pd.Series(starts, index=starts)

    train_idx, _ = next(purged_kfold(3, t1=ends, embargo_pct=0.0))

    assert np.array_equal(train_idx, np.array([2, 3, 4, 5]))


class TestEmbargoSize:
    @staticmethod
    def _non_overlapping(n=20):
        starts = pd.date_range("2025-01-01", periods=n, freq="D")
        return pd.Series(starts, index=starts)

    def test_embargo_removes_samples_a_zero_embargo_keeps(self):
        t1 = self._non_overlapping()

        train_none, test_none = list(purged_kfold(4, t1=t1, embargo_pct=0.0))[1]
        train_emb, test_emb = list(purged_kfold(4, t1=t1, embargo_pct=0.20))[1]

        assert np.array_equal(test_none, test_emb), "test fold must not move"
        assert len(train_emb) < len(train_none), (
            f"embargo removed nothing: {len(train_emb)} train samples with a "
            f"20% embargo vs {len(train_none)} with none"
        )

    def test_embargo_size_scales_with_the_percentage(self):
        t1 = self._non_overlapping(40)

        sizes = []
        for pct in (0.0, 0.10, 0.25):
            train_idx, _ = list(purged_kfold(4, t1=t1, embargo_pct=pct))[1]
            sizes.append(len(train_idx))

        assert sizes[0] > sizes[1] > sizes[2], (
            f"train size did not shrink monotonically with embargo: {sizes}"
        )

    def test_embargoed_samples_sit_immediately_after_the_test_fold(self):
        t1 = self._non_overlapping(20)

        train_none, test_idx = list(purged_kfold(4, t1=t1, embargo_pct=0.0))[1]
        train_emb, _ = list(purged_kfold(4, t1=t1, embargo_pct=0.20))[1]

        removed = sorted(set(train_none) - set(train_emb))
        assert removed, "embargo removed nothing"
        assert min(removed) > max(test_idx), (
            f"embargo removed samples {removed} that are not after the test "
            f"fold ending at {max(test_idx)}"
        )

    def test_embargo_never_touches_the_test_fold(self):
        t1 = self._non_overlapping()
        for pct in (0.0, 0.1, 0.5):
            train_idx, test_idx = list(purged_kfold(4, t1=t1, embargo_pct=pct))[1]
            assert not set(train_idx) & set(test_idx), "train/test overlap"
