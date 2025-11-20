"""model_lstm.py

Production-quality LSTM model for multi-step forecasting.
Implements: configurable architecture, dropout, L2 regularization, learning rate scheduling,
model checkpointing, and early stopping callbacks.

Example usage:
    python model_lstm.py --data_dir processed --save_dir models/lstm_run
"""

import os
import argparse
import numpy as np
import tensorflow as tf
from tensorflow.keras.models import Model
from tensorflow.keras.layers import Input, LSTM, Dense, Dropout, Concatenate
from tensorflow.keras.callbacks import ModelCheckpoint, EarlyStopping, ReduceLROnPlateau
from tensorflow.keras.regularizers import l2

def build_lstm_model(seq_len, n_features, horizon, config):
    inp = Input(shape=(seq_len, 1), name='history_input')
    exog_inp = Input(shape=(seq_len, config.get('n_exog',1)), name='exog_input')

    x = LSTM(config.get('lstm_units',128), return_sequences=False,
             kernel_regularizer=l2(config.get('l2',1e-5)))(inp)
    x = Dropout(config.get('dropout', 0.2))(x)

    # optionally merge exogenous summary
    ex = LSTM(config.get('exog_lstm_units',32), return_sequences=False)(exog_inp)
    x = Concatenate()([x, ex])

    # final dense to produce multi-step output
    out = Dense(horizon, activation='linear', name='forecast')(x)

    model = Model([inp, exog_inp], out)
    opt = tf.keras.optimizers.Adam(learning_rate=config.get('lr',1e-3))
    model.compile(optimizer=opt, loss='mse', metrics=['mae'])
    return model

def main(args):
    # Load prepared numpy arrays
    X_train = np.load(os.path.join(args.data_dir, 'X_train.npy'))
    X_exog_train = np.load(os.path.join(args.data_dir, 'X_exog_train.npy'))
    Y_train = np.load(os.path.join(args.data_dir, 'Y_train.npy'))

    X_val = np.load(os.path.join(args.data_dir, 'X_val.npy'))
    X_exog_val = np.load(os.path.join(args.data_dir, 'X_exog_val.npy'))
    Y_val = np.load(os.path.join(args.data_dir, 'Y_val.npy'))

    # reshape if necessary
    X_train = X_train.reshape((X_train.shape[0], X_train.shape[1], 1))
    X_val = X_val.reshape((X_val.shape[0], X_val.shape[1], 1))

    seq_len = X_train.shape[1]
    horizon = Y_train.shape[1]
    n_exog = X_exog_train.shape[2] if X_exog_train.ndim==3 else 1

    config = {
        'lstm_units': args.lstm_units,
        'exog_lstm_units': args.exog_lstm_units,
        'dropout': args.dropout,
        'l2': args.l2,
        'lr': args.lr,
        'n_exog': n_exog
    }

    model = build_lstm_model(seq_len, 1, horizon, config)
    model.summary()

    os.makedirs(args.save_dir, exist_ok=True)
    checkpoint = ModelCheckpoint(os.path.join(args.save_dir, 'best_model.h5'), save_best_only=True, monitor='val_loss')
    early = EarlyStopping(monitor='val_loss', patience=10, restore_best_weights=True)
    reduce_lr = ReduceLROnPlateau(monitor='val_loss', factor=0.5, patience=5, min_lr=1e-6)

    history = model.fit([X_train, X_exog_train], Y_train,
                        validation_data=([X_val, X_exog_val], Y_val),
                        epochs=args.epochs, batch_size=args.batch_size,
                        callbacks=[checkpoint, early, reduce_lr])

    model.save(os.path.join(args.save_dir, 'final_model.h5'))
    print('Training complete. Models saved to', args.save_dir)

if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--data_dir', type=str, default='processed')
    parser.add_argument('--save_dir', type=str, default='models/lstm_run')
    parser.add_argument('--epochs', type=int, default=100)
    parser.add_argument('--batch_size', type=int, default=128)
    parser.add_argument('--lstm_units', type=int, default=128)
    parser.add_argument('--exog_lstm_units', type=int, default=32)
    parser.add_argument('--dropout', type=float, default=0.2)
    parser.add_argument('--l2', type=float, default=1e-5)
    parser.add_argument('--lr', type=float, default=1e-3)
    args = parser.parse_args()
    main(args)
