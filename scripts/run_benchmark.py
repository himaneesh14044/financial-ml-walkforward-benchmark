"""Run the synthetic conventional-vs-wavelet feature benchmark."""
from pathlib import Path
import sys
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from src.benchmark import make_synthetic_ohlcv, compare_feature_sets


def main():
    frame = make_synthetic_ohlcv()
    metrics, predictions = compare_feature_sets(frame, n_splits=5, cost_bps=5.0)
    summary = metrics.groupby(["feature_set", "model"]).agg(
        accuracy=("accuracy", "mean"),
        balanced_accuracy=("balanced_accuracy", "mean"),
        roc_auc=("roc_auc", "mean"),
        mean_fold_sharpe=("strategy_sharpe", "mean"),
        mean_fold_return=("strategy_cumulative_return", "mean"),
    ).reset_index()
    print(summary.to_string(index=False))
    output = ROOT / "outputs"
    output.mkdir(exist_ok=True)
    metrics.to_csv(output / "fold_metrics.csv", index=False)
    predictions.to_csv(output / "oos_predictions.csv", index=False)
    summary.to_csv(output / "summary.csv", index=False)
    print(f"Saved benchmark outputs to {output}")


if __name__ == "__main__":
    main()
