"""Exact SHAP values for linear models with independent features
(interventional, background = the model's own training data).

phi_i = w_i * (x_i - E[x_i]). For logistic regression this explains the
log-odds (decision function), not the probability.
"""
import numpy as np


def explain_linear(model, X, background):
    coef = np.atleast_2d(np.asarray(model.coef_, dtype=float))   # (k, p)
    intercept = np.atleast_1d(np.asarray(model.intercept_, dtype=float))
    mu = background.mean(axis=0)
    phi = (X - mu)[:, :, None] * coef.T[None, :, :]               # (n, p, k)
    expected = mu @ coef.T + intercept                             # (k,)
    return phi, expected
