"""Leakage-aware financial feature engineering and walk-forward benchmarks."""
from __future__ import annotations
import numpy as np
import pandas as pd
import pywt
from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (accuracy_score, balanced_accuracy_score,
    precision_score, recall_score, roc_auc_score)
from sklearn.model_selection import TimeSeriesSplit
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler


def make_synthetic_ohlcv(n=1200, seed=23):
    """Create deterministic OHLCV-like data with weak autocorrelation and regimes."""
    rng = np.random.default_rng(seed)
    shocks = rng.normal(0.0002, 0.012, n)
    for i in range(1, n):
        shocks[i] += 0.08 * shocks[i-1]
    regime = np.where(np.arange(n) > n * 0.65, 1.35, 1.0)
    returns = shocks * regime
    close = 100 * np.exp(np.cumsum(returns))
    volume = rng.lognormal(mean=12, sigma=0.35, size=n)
    return pd.DataFrame({"Close": close, "Volume": volume},
                        index=pd.bdate_range("2018-01-01", periods=n))


def _rolling_wavelet_features(log_returns, window=32, wavelet="db4"):
    output = pd.DataFrame(index=log_returns.index,
        columns=["dwt_approx_energy", "dwt_detail_energy"], dtype=float)
    for end in range(window - 1, len(log_returns)):
        sample = np.array(log_returns.iloc[end-window+1:end+1], dtype=float, copy=True)
        if not np.isfinite(sample).all():
            continue
        w = pywt.Wavelet(wavelet)
        level = min(2, pywt.dwt_max_level(len(sample), w.dec_len))
        coeffs = pywt.wavedec(sample, w, level=level, mode="symmetric")
        output.iloc[end, 0] = float(np.mean(coeffs[0] ** 2))
        details = np.concatenate([c.ravel() for c in coeffs[1:]])
        output.iloc[end, 1] = float(np.mean(details ** 2))
    return output


def make_features(frame, include_wavelets=False, wavelet_window=32):
    """Create causal features at t and next-period direction/return labels."""
    if not {"Close", "Volume"}.issubset(frame.columns):
        raise ValueError("frame must contain Close and Volume columns")
    close = frame["Close"].astype(float)
    log_return = np.log(close).diff()
    features = pd.DataFrame(index=frame.index)
    features["return_1"] = log_return
    features["return_5"] = np.log(close / close.shift(5))
    features["return_10"] = np.log(close / close.shift(10))
    features["volatility_10"] = log_return.rolling(10).std()
    features["volatility_20"] = log_return.rolling(20).std()
    features["volume_change"] = frame["Volume"].pct_change()
    if include_wavelets:
        features = features.join(_rolling_wavelet_features(log_return, window=wavelet_window))
    future_return = log_return.shift(-1)
    target = (future_return > 0).astype(int).where(future_return.notna())
    data = features.replace([np.inf, -np.inf], np.nan).copy()
    data["target"] = target
    data["future_return"] = future_return
    return data.dropna()


def _models(seed=19):
    return {
        "logistic_regression": make_pipeline(
            StandardScaler(), LogisticRegression(max_iter=2000, class_weight="balanced")),
        "random_forest": RandomForestClassifier(
            n_estimators=250, min_samples_leaf=5, class_weight="balanced",
            random_state=seed, n_jobs=-1),
        "hist_gradient_boosting": HistGradientBoostingClassifier(
            max_iter=150, learning_rate=0.06, max_leaf_nodes=15, random_state=seed),
    }


def walk_forward_benchmark(data, n_splits=5, cost_bps=5.0, seed=19):
    """Evaluate models on expanding chronological folds; return metrics and OOS rows."""
    excluded = {"target", "future_return"}
    feature_cols = [c for c in data.columns if c not in excluded]
    X = data[feature_cols].astype(float)
    y = data["target"].astype(int)
    splitter = TimeSeriesSplit(n_splits=n_splits)
    metric_rows, prediction_rows = [], []
    for fold, (train_idx, test_idx) in enumerate(splitter.split(X), start=1):
        X_train, X_test = X.iloc[train_idx], X.iloc[test_idx]
        y_train, y_test = y.iloc[train_idx], y.iloc[test_idx]
        if y_train.nunique() < 2:
            continue
        for model_name, model in _models(seed).items():
            model.fit(X_train, y_train)
            pred = model.predict(X_test).astype(int)
            probability = model.predict_proba(X_test)[:, 1]
            auc = roc_auc_score(y_test, probability) if y_test.nunique() == 2 else np.nan
            future = data["future_return"].iloc[test_idx].to_numpy()
            position = pred.astype(float)
            previous = np.r_[0.0, position[:-1]]
            turnover = np.abs(position - previous)
            net_returns = position * future - turnover * (cost_bps / 10000.0)
            metric_rows.append({
                "fold": fold, "model": model_name,
                "accuracy": accuracy_score(y_test, pred),
                "balanced_accuracy": balanced_accuracy_score(y_test, pred),
                "precision": precision_score(y_test, pred, zero_division=0),
                "recall": recall_score(y_test, pred, zero_division=0),
                "roc_auc": auc,
                "strategy_mean_return": float(np.mean(net_returns)),
                "strategy_sharpe": float(np.mean(net_returns) / (np.std(net_returns, ddof=1) + 1e-12) * np.sqrt(252)),
                "strategy_cumulative_return": float(np.prod(1 + net_returns) - 1),
            })
            prediction_rows.append(pd.DataFrame({
                "date": X_test.index, "fold": fold, "model": model_name,
                "actual": y_test.to_numpy(), "prediction": pred,
                "probability_up": probability, "future_return": future,
                "net_strategy_return": net_returns,
            }))
    metrics = pd.DataFrame(metric_rows)
    predictions = pd.concat(prediction_rows, ignore_index=True) if prediction_rows else pd.DataFrame()
    return metrics, predictions


def compare_feature_sets(frame, n_splits=5, cost_bps=5.0, seed=19):
    """Run the same model/validation setup on raw and wavelet-enhanced features."""
    results = []
    for feature_set, include_wavelets in [("conventional", False), ("conventional_plus_dwt", True)]:
        data = make_features(frame, include_wavelets=include_wavelets)
        metrics, predictions = walk_forward_benchmark(
            data, n_splits=n_splits, cost_bps=cost_bps, seed=seed)
        metrics.insert(0, "feature_set", feature_set)
        predictions.insert(0, "feature_set", feature_set)
        results.append((metrics, predictions))
    return (pd.concat([x[0] for x in results], ignore_index=True),
            pd.concat([x[1] for x in results], ignore_index=True))
