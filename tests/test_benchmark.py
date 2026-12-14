import numpy as np
from src.benchmark import make_features, make_synthetic_ohlcv, walk_forward_benchmark


def test_target_is_next_period_direction():
    frame = make_synthetic_ohlcv(n=100, seed=5)
    data = make_features(frame, include_wavelets=False)
    expected = np.log(frame["Close"]).diff().shift(-1).reindex(data.index)
    assert np.array_equal(data["target"].to_numpy(), (expected > 0).astype(int).to_numpy())
    assert np.allclose(data["future_return"], expected)


def test_wavelet_features_are_finite_and_present():
    data = make_features(make_synthetic_ohlcv(n=160), include_wavelets=True)
    assert {"dwt_approx_energy", "dwt_detail_energy"}.issubset(data.columns)
    assert np.isfinite(data.select_dtypes("number").to_numpy()).all()


def test_walk_forward_outputs_only_test_predictions():
    data = make_features(make_synthetic_ohlcv(n=260), include_wavelets=False)
    metrics, predictions = walk_forward_benchmark(data, n_splits=3)
    assert not metrics.empty
    assert not predictions.empty
    assert set(predictions["model"]) == {
        "logistic_regression", "random_forest", "hist_gradient_boosting"}
    assert predictions.groupby("model")["date"].apply(lambda x: x.is_monotonic_increasing).all()
    assert predictions["prediction"].isin([0, 1]).all()
