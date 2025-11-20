"""interpretability_shap.py

Guide script to compute SHAP values for time series models (post-training).
Notes:
- Running SHAP on sequence models is computationally heavy.
- Strategy: explain the model with a windowed approach or explain a surrogate (tree) model trained on model predictions.

Example workflows included:
1) KernelSHAP on a small set of examples (very slow).
2) Permutation feature importance across lag features.

This script contains helper functions and example calls.
"""

import numpy as np
import pandas as pd
import joblib
import shap
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_absolute_error
import os

def surrogate_shap_explanation(X_train, y_train, X_test, model_predict_fn, feature_names):
    # Build a surrogate regressor that learns to predict the DL model outputs from engineered features.
    # This allows fast tree-based SHAP explanations.
    rf = RandomForestRegressor(n_estimators=200, random_state=42)
    rf.fit(X_train, y_train)
    explainer = shap.TreeExplainer(rf)
    shap_values = explainer.shap_values(X_test)
    # Return mean absolute SHAP per feature
    mean_abs_shap = np.mean(np.abs(shap_values), axis=0)
    return dict(zip(feature_names, mean_abs_shap))

def permutation_importance(feature_matrix, target, model_predict_fn, metric_fn, n_repeats=20):
    # Basic permutation importance for time series features (use on held-out set)
    baseline = metric_fn(target, model_predict_fn(feature_matrix))
    importances = np.zeros(feature_matrix.shape[1])
    rng = np.random.RandomState(42)
    for i in range(feature_matrix.shape[1]):
        scores = []
        for _ in range(n_repeats):
            X_perm = feature_matrix.copy()
            rng.shuffle(X_perm[:, i])
            scores.append(metric_fn(target, model_predict_fn(X_perm)))
        importances[i] = np.mean(scores) - baseline
    return importances

if __name__ == '__main__':
    print('This file contains helper functions for SHAP + permutation importance. Use after training a model.')
