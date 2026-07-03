import numpy as np
import pandas as pd

from src.features import supervised_features, temporal_folds


def test_lags_use_only_past_values():
    series = pd.Series(np.arange(250.0), index=pd.date_range("2020-01-01", periods=250, freq="h"))
    frame = supervised_features(series)
    row = frame.iloc[0]
    timestamp = frame.index[0]
    assert row["lag_1"] == series.loc[timestamp - pd.Timedelta(hours=1)]
    assert row["rolling_mean_24"] == series.loc[: timestamp - pd.Timedelta(hours=1)].tail(24).mean()


def test_temporal_folds_do_not_overlap():
    for train, test in temporal_folds(200, horizon=24, folds=3):
        assert train.max() < test.min()
        assert len(test) == 24

