# Financial ML Walk-Forward Benchmark

A reproducible benchmark for comparing financial time-series classifiers under chronological, out-of-sample evaluation.

## Research question
Do wavelet-derived features add measurable out-of-sample value beyond conventional return, momentum and volatility features?

## Experiments
- Feature sets: conventional market features vs conventional + trailing DWT features.
- Models: Logistic Regression, Random Forest and HistGradientBoosting.
- Validation: expanding-window TimeSeriesSplit; no random shuffling.
- Metrics: accuracy, balanced accuracy, precision, recall, ROC-AUC where defined.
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

## Interpretation
This is an experimental framework, not a trading system. Financial returns are non-stationary, noisy and subject to regime shifts. A small backtest is not evidence of deployable profitability. Real research should include point-in-time data, delisted assets, survivorship controls, realistic execution assumptions, multiple-testing controls and a final untouched test period.
