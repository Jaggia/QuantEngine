import pandas as pd
import pytest

from src.afml.importance import mean_decrease_accuracy


class _SignalModel:
    def predict(self, X):
        return (X["signal"].to_numpy() > 0.5).astype(int)


def test_mean_decrease_accuracy_repeats_are_seeded_and_report_std():
    X = pd.DataFrame(
        {
            "signal": [0, 1] * 20,
            "noise": [0, 0, 1, 1] * 10,
        }
    )
    y = X["signal"].to_numpy()

    first = mean_decrease_accuracy(_SignalModel(), X, y, n_repeats=10, random_state=7)
    second = mean_decrease_accuracy(_SignalModel(), X, y, n_repeats=10, random_state=7)

    pd.testing.assert_series_equal(first, second)
    pd.testing.assert_series_equal(first.attrs["std"], second.attrs["std"])
    assert first.attrs["n_repeats"] == 10
    assert first["signal"] > first["noise"]
    assert first.attrs["std"]["signal"] > 0


def test_mean_decrease_accuracy_rejects_nonpositive_repeat_count():
    X = pd.DataFrame({"signal": [0, 1]})
    y = [0, 1]

    with pytest.raises(ValueError, match="n_repeats"):
        mean_decrease_accuracy(_SignalModel(), X, y, n_repeats=0)
