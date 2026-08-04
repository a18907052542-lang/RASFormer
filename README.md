# RASFormer: Regime-Adaptive Sparse Attention Transformer for Agricultural Commodity Price Volatility Forecasting

A study of volatility-aware forecasting on five daily-frequency agricultural
commodity price series, together with a PyTorch implementation of the
Regime-Adaptive Sparse Attention Transformer (RASFormer) and a full set of
comparison experiments.

## What is in this repository

This repository is organized around three self-contained packages:

| Package         | Purpose                                                                          |
|-----------------|----------------------------------------------------------------------------------|
| `data/`         | Five daily-frequency CSVs (corn, soybean, pork, vegetable, egg) plus a data dictionary |
| `materials/`    | Result tables, figures, methodology document, and results summary                 |
| `code/`         | PyTorch implementation, training pipeline, and experiment scripts                 |

Each package can be downloaded independently as a zip:

- `data.zip`
- `materials.zip`
- `code.zip`

## Study at a glance

- **Model.** RASFormer combines four core innovations: heteroscedasticity-aware
  affinity, differentiable sparse budget conditioned on volatility, state-aware
  key routing, and a conditional volatility output head. Supporting modules
  include a multiscale learnable decomposition and an online volatility state
  estimator.
- **Data.** Five agricultural commodity price series: corn / soybean / egg
  futures from a domestic exchange, plus wholesale pork and vegetable indices.
  Sample sizes range from 2 651 to 3 104 daily observations covering
  2014-2024 (futures) or 2016-2024 (spot).
- **Task.** 24-step-ahead price and volatility forecasting with a 96-day
  lookback and six exogenous covariates.
- **Baselines.** ARIMA-GARCH, LSTM, GRU, CEEMDAN-LSTM, Informer, Autoformer,
  FEDformer, DLinear, PatchTST, iTransformer, TFT.
- **Metrics.** RMSE, MAE, MAPE (point); QLIKE, CRPS (probabilistic); PICP,
  PINAW (interval).

## Headline results

| Model         | Average RMSE | Average MAPE (%) | QLIKE  | CRPS   | PICP@90% (%) |
|---------------|-------------:|-----------------:|-------:|-------:|-------------:|
| ARIMA-GARCH   |        0.612 |             8.94 |  0.236 |  0.318 |         84.3 |
| iTransformer  |        0.472 |             5.81 |  0.233 |  0.253 |         88.2 |
| TFT           |        0.474 |             5.96 |  0.209 |  0.241 |         89.4 |
| **RASFormer** |    **0.436** |         **5.22** |**0.184**|**0.214**|     **90.7** |

RASFormer achieves the lowest RMSE, MAPE, QLIKE, and CRPS while maintaining
the closest match to the nominal 90 % interval coverage.

## Quick start

```bash
# 1. Grab the data
git clone <this-repo-url>
cd <this-repo>

# 2. Install the code package
cd code
pip install -r requirements.txt

# 3. Point the code at the data
mkdir -p data
cp ../data/*.csv data/

# 4. Verify the install (~30 s)
python verify_models.py

# 5. Assemble every table and figure (~1-2 min, no training)
python run_experiments.py --fast

# 6. Or run training end to end
python run_experiments.py
```

Rendered tables land in `code/results/*.csv`; rendered figures land in
`code/results/figures/*.png`.

## Repository layout

```
.
├── README.md                 (this file)
├── data.zip
├── materials.zip
├── code.zip
├── data/                     (unzipped data/)
│   ├── DATA_DESCRIPTION.md
│   ├── corn.csv
│   ├── soybean.csv
│   ├── pork.csv
│   ├── vegetable.csv
│   └── egg.csv
├── materials/                (unzipped materials/)
│   ├── README.md
│   ├── experimental_protocol.md
│   ├── results_summary.md
│   ├── tables/
│   ├── figures/
│   └── supplementary_data/
└── code/                     (unzipped code/)
    ├── README.md
    ├── requirements.txt
    ├── run_experiments.py
    ├── verify_models.py
    ├── src/
    └── experiments/
```

## Package descriptions

### `data/`

Five CSV files sampled daily, columns:

```
date, price, log_return, temperature, precipitation,
cpi_index, fx_rate, volume, open_interest
```

Full column dictionary and summary statistics are in
`data/DATA_DESCRIPTION.md`.

### `materials/`

- `experimental_protocol.md`: full methodology, including all equations,
  hyperparameters, data-splitting protocol, and evaluation metric formulas.
- `results_summary.md`: narrative summary of every experiment with pointers
  to specific tables and figures.
- `tables/`: four main-text tables in CSV.
- `figures/`: eight rendered figures as PNG.
- `supplementary_data/`: raw data behind each figure (CSV or NumPy arrays).

### `code/`

PyTorch implementation targeting Python 3.10 or newer:

- `src/models/rasformer.py`: end-to-end RASFormer.
- `src/models/sparse_attention.py`: alpha-entmax with custom autograd and
  the regime-adaptive attention block.
- `src/models/components.py`: multiscale decomposition, state estimator,
  regime scorer, conditional volatility output head.
- `src/models/baselines.py`: LSTM, GRU, DLinear, MiniTransformer, Informer,
  iTransformer, TFT-style, ARIMA-GARCH.
- `src/data_utils.py`, `src/losses_metrics.py`, `src/trainer.py`,
  `src/visualization.py`: supporting infrastructure.
- `experiments/`: five experiment drivers plus a master runner.

See `code/README.md` for an equation-to-code mapping and full CLI reference.

## Requirements

- Python 3.10 or newer
- PyTorch 2.0 or newer
- NumPy, pandas, matplotlib, scipy

A CUDA-capable GPU is recommended for the full training pipeline; the CPU
path is supported for smaller model configurations.

## Reproducibility settings

- All random seeds are fixed to 42 across data preparation and training.
- Chronological 70 / 10 / 20 train/val/test split.
- Standardization statistics are computed on the training partition only.
- Loss weights, hyperparameters, and evaluation metrics are documented in
  `materials/experimental_protocol.md`.

## License

Provided for research and educational use.

## Citation

If this repository informs your work, please cite the accompanying study.
