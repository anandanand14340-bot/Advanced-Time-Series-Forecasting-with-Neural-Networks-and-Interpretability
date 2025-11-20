"""data_preprocessing.py

Responsibilities:
- Load the CSV dataset.
- Handle missing values robustly (interpolation and forward/backfill).
- Create lag features and rolling statistics.
- Normalize/standardize features and output train/val/test splits and numpy sequences for DL models.

Usage examples:
    python data_preprocessing.py --input data/synthetic_nonlinear_timeseries_10000.csv --output processed/
"""

import os
import argparse
import pandas as pd
import numpy as np
from sklearn.preprocessing import StandardScaler
import joblib

def create_lag_features(df, value_col='value', lags=(1,24,168)):
    for lag in lags:
        df[f'lag_{lag}'] = df[value_col].shift(lag)
    # rolling features
    df['rolling_mean_24'] = df[value_col].rolling(window=24, min_periods=1).mean()
    df['rolling_std_24'] = df[value_col].rolling(window=24, min_periods=1).std().fillna(0)
    return df

def make_sequences(values, exogs, seq_len, horizon):
    X, X_exog, Y = [], [], []
    for i in range(len(values) - seq_len - horizon + 1):
        X.append(values[i:i+seq_len])
        X_exog.append(exogs[i:i+seq_len])
        Y.append(values[i+seq_len:i+seq_len+horizon])
    return np.array(X), np.array(X_exog), np.array(Y)

def main(args):
    df = pd.read_csv(args.input, parse_dates=['timestamp'])
    df = df.sort_values('timestamp').reset_index(drop=True)

    # Robust missing value handling
    if df['value'].isna().any():
        df['value'] = df['value'].interpolate(method='time')
        df['value'] = df['value'].fillna(method='ffill').fillna(method='bfill')

    df = create_lag_features(df)

    feature_cols = [c for c in df.columns if c not in ['timestamp']]
    df_feat = df[feature_cols].fillna(method='ffill').fillna(method='bfill').fillna(0)

    os.makedirs(args.output, exist_ok=True)

    # split: 80% train, 10% val, 10% test (by time)
    n = len(df_feat)
    n_train = int(0.8*n)
    n_val = int(0.9*n)

    train_df = df_feat.iloc[:n_train]
    val_df = df_feat.iloc[n_train:n_val]
    test_df = df_feat.iloc[n_val:]

    scaler = StandardScaler()
    train_vals = scaler.fit_transform(train_df)
    val_vals = scaler.transform(val_df)
    test_vals = scaler.transform(test_df)

    joblib.dump(scaler, os.path.join(args.output, 'scaler.pkl'))

    # Save processed CSVs for inspection
    train_df.to_csv(os.path.join(args.output, 'train_processed.csv'), index=False)
    val_df.to_csv(os.path.join(args.output, 'val_processed.csv'), index=False)
    test_df.to_csv(os.path.join(args.output, 'test_processed.csv'), index=False)

    # Also create sequences for deep learning models
    seq_len = args.seq_len
    horizon = args.horizon

    values = df['value'].values
    exogs = df['exog'].values.reshape(-1,1)

    X_train, X_exog_train, Y_train = make_sequences(values[:n_train+seq_len], exogs[:n_train+seq_len], seq_len, horizon)
    X_val, X_exog_val, Y_val = make_sequences(values[n_train:n_val+seq_len], exogs[n_train:n_val+seq_len], seq_len, horizon)
    X_test, X_exog_test, Y_test = make_sequences(values[n_val:], exogs[n_val:], seq_len, horizon)

    np.save(os.path.join(args.output, 'X_train.npy'), X_train)
    np.save(os.path.join(args.output, 'X_exog_train.npy'), X_exog_train)
    np.save(os.path.join(args.output, 'Y_train.npy'), Y_train)

    np.save(os.path.join(args.output, 'X_val.npy'), X_val)
    np.save(os.path.join(args.output, 'X_exog_val.npy'), X_exog_val)
    np.save(os.path.join(args.output, 'Y_val.npy'), Y_val)

    np.save(os.path.join(args.output, 'X_test.npy'), X_test)
    np.save(os.path.join(args.output, 'X_exog_test.npy'), X_exog_test)
    np.save(os.path.join(args.output, 'Y_test.npy'), Y_test)

    print('Preprocessing complete. Processed files saved to', args.output)

if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--input', type=str, default='data/synthetic_nonlinear_timeseries_10000.csv')
    parser.add_argument('--output', type=str, default='processed')
    parser.add_argument('--seq_len', type=int, default=168)  # 1 week of hourly input
    parser.add_argument('--horizon', type=int, default=24)   # next 24 hours
    parser.add_argument('--preview', action='store_true')
    args = parser.parse_args()
    main(args)
