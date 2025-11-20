#!/usr/bin/env bash
set -e
python data_preprocessing.py --input data/synthetic_nonlinear_timeseries_10000.csv --output processed --seq_len 168 --horizon 24
python baseline_sarimax.py
python model_lstm.py --data_dir processed --save_dir models/lstm_run --epochs 50 --batch_size 128
