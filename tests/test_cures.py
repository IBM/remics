"""CuReS: scores and metrics must be out-of-fold."""
import os
import sys

import numpy as np
import pandas as pd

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
