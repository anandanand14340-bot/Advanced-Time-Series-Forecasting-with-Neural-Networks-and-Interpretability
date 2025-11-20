# Advanced Time Series Forecasting with Neural Networks and Interpretability

This project contains a production-ready codebase for multi-step time series forecasting using
LSTM (TensorFlow/Keras) and a strong traditional baseline (SARIMAX via statsmodels).
A synthetic, non-linear hourly dataset with 10,000 rows is included.

## Contents
- `data/synthetic_nonlinear_timeseries_10000.csv` — Generated dataset (timestamp, value, exog)
- `data_preprocessing.py` — Data cleaning, feature engineering, sequence creation
- `model_lstm.py` — LSTM model implementation, training, and saving checkpoints
- `baseline_sarimax.py` — SARIMAX baseline (with example configuration)
- `interpretability_shap.py` — How to compute SHAP values adapted for time series (post-training)
- `train_and_evaluate.py` — Orchestrator script to run training, evaluation, and produce metrics
- `report.txt` — Textual comparative analysis and interpretability findings
- `requirements.txt` — Python dependencies
- `run_examples.sh` — Example commands to run training and evaluation

## Quick start
1. Create a virtual environment and install dependencies:
   ```
   python -m venv venv
   source venv/bin/activate
   pip install -r requirements.txt
   ```
2. Inspect data:
   ```
   python data_preprocessing.py --preview
   ```
3. Train LSTM:
   ```
   python train_and_evaluate.py --model lstm --config configs/lstm_config.json
   ```
4. Run baseline:
   ```
   python baseline_sarimax.py
   ```

See `report.txt` for analysis and recommended hyperparameters.
