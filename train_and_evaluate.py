"""train_and_evaluate.py

Orchestrator to run preprocessing, train chosen model (LSTM), run baseline, and save metrics & plots.
This script simply calls the other modules. It is written so it can be used in CI / experiments.
"""

import argparse
import subprocess
import json
import os

def run_preprocessing(args):
    cmd = f'python data_preprocessing.py --input data/synthetic_nonlinear_timeseries_10000.csv --output processed --seq_len {args.seq_len} --horizon {args.horizon}'
    print('Running:', cmd)
    subprocess.check_call(cmd, shell=True)

def run_lstm(args):
    cmd = f'python model_lstm.py --data_dir processed --save_dir models/lstm_run --epochs {args.epochs} --batch_size {args.batch_size} --lstm_units {args.lstm_units} --dropout {args.dropout} --lr {args.lr}'
    print('Running:', cmd)
    subprocess.check_call(cmd, shell=True)

def run_baseline():
    cmd = 'python baseline_sarimax.py'
    print('Running:', cmd)
    subprocess.check_call(cmd, shell=True)

if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--seq_len', type=int, default=168)
    parser.add_argument('--horizon', type=int, default=24)
    parser.add_argument('--epochs', type=int, default=100)
    parser.add_argument('--batch_size', type=int, default=128)
    parser.add_argument('--lstm_units', type=int, default=128)
    parser.add_argument('--dropout', type=float, default=0.2)
    parser.add_argument('--lr', type=float, default=1e-3)
    args = parser.parse_args()

    run_preprocessing(args)
    run_baseline()
    run_lstm(args)
