# Financial ML Walk-Forward Benchmark

A reproducible benchmark for comparing financial time-series classifiers under chronological, out-of-sample evaluation. This project focuses on experimental design, leakage controls and model/feature comparisons.

## Research question
Do wavelet-derived features add measurable out-of-sample value beyond conventional return, momentum and volatility features?

## Experiments
- Feature sets: conventional market features vs conventional + trailing DWT features.
- Models: Logistic Regression, Random Forest and HistGradientBoosting.
- Validation: expanding-window TimeSeriesSplit; no random shuffling.
- Metrics: accuracy, balanced accuracy, precision, recall and ROC-AUC where defined.
- Trading diagnostic: long/flat strategy with turnover-based transaction costs.

## Quick start
```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
python scripts/run_benchmark.py
pytest -q
```

## Data
The default demo creates deterministic synthetic OHLCV-like data so the pipeline runs without API keys or external data dependencies. Replace it with a licensed, point-in-time dataset before drawing conclusions about real markets.

## Leakage controls
- Features at time t use observations no later than t.
- Target is the next-period direction / return.
- Splits preserve temporal order.
- The scaler is fitted inside each training fold using a Pipeline.
- Performance is aggregated over held-out folds only.

## Outputs
The benchmark runner writes fold-level metrics, predictions and a compact summary to CSV files under `outputs/`. Compare feature sets on held-out folds rather than treating training fit as evidence of generalization.

## Interpretation and limitations
This is an experimental framework, not a trading system. Financial returns are non-stationary, noisy and subject to regime shifts. A small backtest is not evidence of deployable profitability. Real research should include point-in-time data, delisted assets, survivorship controls, realistic execution assumptions, multiple-testing controls and a final untouched test period.

## Related projects
- [Financial Time-Series ML + Wavelet Analysis](https://github.com/himaneesh14044/financial-time-series-ml) — end-to-end financial feature engineering, wavelet features, regression and backtest.
- [Wavelet Financial Signal Analysis](https://github.com/himaneesh14044/wavelet-financial-signal-analysis) — focused DWT/CWT, denoising and reconstruction diagnostics.
- See the [portfolio overview](https://github.com/himaneesh14044/financial-time-series-ml/blob/main/PORTFOLIO_OVERVIEW.md) for the combined project map.
