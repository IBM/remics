"""CuReS: scores and metrics must be out-of-fold."""
import os
import sys

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', 'src'))
from remics import cures  # noqa: E402

cures.N_JOBS = 1


def _null_data(n=80, p=200, seed=0):
    rng = np.random.default_rng(seed)
    X = pd.DataFrame(rng.standard_normal((n, p)), columns=[f'g{i}' for i in range(p)])
    y = np.repeat([0, 1], n // 2)
    return X, y


def test_null_phenotype_is_chance_out_of_fold():
    X, y = _null_data()
    sc, res = cures.get_cures(X, y)
    assert res['in_sample']['f1'] > 0.9            # v0.1 reported this
    assert 0.25 < res['ROC AUC'] < 0.75 and res['f1'] < 0.75
    assert sc.shape == (len(y), 1)


def test_signal_is_found_out_of_fold():
    rng = np.random.default_rng(1)
    X, y = _null_data(n=120, p=20, seed=1)
    X['g0'] += 1.5 * (2 * y - 1)
    sc, res = cures.get_cures(X, y)
    assert res['ROC AUC'] > 0.8
    # out-of-fold scores separate the classes
    assert sc[y == 1, 0].mean() > sc[y == 0, 0].mean()



def test_input_not_mutated_and_multiclass():
    X, _ = _null_data(n=90, p=6, seed=3)
    X['index'] = np.arange(len(X))
    y = np.repeat([1, 2, 3], 30)
    X.loc[y == 2, 'g1'] += 2
    X.loc[y == 3, 'g2'] += 2
    before = X.copy()
    sc, res = cures.get_cures(X, y, multi_class=True)
    pd.testing.assert_frame_equal(X, before)
    assert sc.shape == (90, 3) and res['ROC AUC'] > 0.8
    assert res['confusion matrix'].shape == (3, 3)


def test_get_prediction_seeded():
    X, y = _null_data(n=80, p=10, seed=4)
    a = cures.get_prediction(X, y, seed=3)['ROC AUC']
    b = cures.get_prediction(X, y, seed=3)['ROC AUC']
    assert a == b
    r = cures.get_prediction(X, y, cross_val=True)
    assert 0.2 < r['ROC AUC'] < 0.8


def test_oof_scores_include_intercept():
    """Returned CuReS are the fold models' full linear predictors: sigmoid(score) = P(case)."""
    rng = np.random.default_rng(5)
    X = pd.DataFrame(rng.standard_normal((100, 5)), columns=list('abcde'))
    y = (X['a'] + rng.standard_normal(100) > 1.0).astype(int).values      # imbalanced
    sc, res = cures.get_cures(X, y)
    np.testing.assert_allclose(1 / (1 + np.exp(-sc[:, 0])), res['oof_proba'][:, 1], atol=1e-8)


def test_pheno_series_aligned_to_index():
    rng = np.random.default_rng(6)
    X = pd.DataFrame(rng.standard_normal((80, 4)), index=[f's{i}' for i in range(80)])
    y = pd.Series(np.repeat([0, 1], 40), index=X.index)
    X.iloc[:, 0] += 2 * y.values
    a = cures.get_cures(X, y)[1]['ROC AUC']
    b = cures.get_cures(X, y.sample(frac=1, random_state=0))[1]['ROC AUC']   # shuffled labels
    assert a == b and a > 0.8


def test_clear_errors():
    X, y = _null_data(n=40, p=4)
    y = y.copy(); y[:3] = 2                       # a class with 3 samples
    with pytest.raises(ValueError, match='too few'):
        cures.get_cures(X, y)
    X2, y2 = _null_data(n=40, p=4)
    X2.iloc[0, 0] = np.nan
    with pytest.raises(ValueError, match='NaN'):
        cures.get_cures(X2, y2)
    with pytest.raises(ValueError, match='labels'):
        cures.get_cures(X2.iloc[1:].fillna(0), y2)
