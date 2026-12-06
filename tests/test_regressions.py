"""Regression tests for the audit of fix-null-scaling (null='gaussian' calibration, CuNA cutoffs,
packaging)."""
import itertools
import os
import sys
import warnings

import numpy as np
import pandas as pd
import pytest

ROOT = os.path.join(os.path.dirname(__file__), '..')
sys.path.insert(0, os.path.join(ROOT, 'src'))
from remics import cumulants, cuna, engine as eg  # noqa: E402


@pytest.fixture(scope='module')
def X():
    rng = np.random.default_rng(3)
    n, p = 150, 6
    Z = rng.standard_normal((n, p)) @ rng.standard_normal((p, p)) * 0.5 + rng.standard_normal((n, p))
    return pd.DataFrame(Z, columns=[f'f{i}' for i in range(p)])


@pytest.mark.parametrize('order', [2, 3])
def test_gaussian_null_integer_calibrate(X, order):
    """calibrate=<int> crashed: the order-2 |z| histogram was on ZBINS, not the FINE grid."""
    res, _ = cumulants.get_cumulants(X, order=order, null='gaussian', calibrate=3,
                                     return_vectors=False)
    assert set(res['order']) == set(range(1, order + 1))
    assert res['P'].between(0, 1).all()


def test_order2_gaussian_is_exact_t_test_regardless_of_calibrate(X):
    a, _ = cumulants.get_cumulants(X, order=2, null='gaussian', calibrate=3, return_vectors=False)
    b, _ = cumulants.get_cumulants(X, order=2, null='gaussian', calibrate=0, return_vectors=False)
    np.testing.assert_allclose(a['P'].values, b['P'].values)


def test_scan_order2_honours_edges():
    Z = eg.standardize(np.random.default_rng(0).standard_normal((60, 5)))
    for stat in ('model', 'wald'):
        h = eg.scan_order2(Z, 1.0, stat, eg.FINE)[3]
        assert len(h) == len(eg.FINE) - 1 and h.sum() == 10


def test_null_tail_follows_transform():
    """The simulated null must get the data's transform; rank-INT bounds |values| (~3 at n=200)."""
    Z = eg.standardize(np.random.default_rng(1).standard_normal((200, 4)))
    t_int, N = eg.null_tail(Z, 3, 20, seed=0, transform='int')
    t_z, N2 = eg.null_tail(Z, 3, 20, seed=0, transform='zscore')
    assert N == N2
    assert not np.array_equal(t_z, t_int)          # different null distributions
    with pytest.raises(ValueError):
        eg.null_tail(Z, 3, 1, transform='rank')


def _table():
    rows = []
    for c in range(3):
        feats = [f'C{c}_{i}' for i in range(5)]
        for o in (3, 4):
            for t in itertools.combinations(feats, o):
                rows.append(('&'.join(t), 5.0, 1e-6))
    return pd.DataFrame(rows, columns=['index', 'Z', 'P'])


def test_cuna_unreachable_cutoff_is_skipped_not_emptying():
    df = _table()
    ref, *_ = cuna.get_network(df.copy(), 0, [1e-2], community_flag=0)
    assert len(ref) > 0
    with pytest.warns(UserWarning, match='cutoff is ignored'):
        g, *_ = cuna.get_network(df.copy(), 0, [1e-2, 1e-12], community_flag=0)
    assert len(g) == len(ref)


def test_cuna_cutoff_order_irrelevant():
    df = _table()
    df.loc[df['index'].str.startswith('C0'), 'P'] = 1e-3      # C0 only passes the loose cutoff
    with warnings.catch_warnings():
        warnings.simplefilter('ignore')
        a, *_ = cuna.get_network(df.copy(), 0, [1e-2, 1e-4], community_flag=0, stable='any')
        b, *_ = cuna.get_network(df.copy(), 0, [1e-4, 1e-2], community_flag=0, stable='any')
    key = lambda g: sorted(zip(g.v1, g.v2, g['count']))
    assert key(a) == key(b)


def test_cuna_all_cutoffs_unreachable_gives_empty_network():
    with pytest.warns(UserWarning):
        g, nodes, comm, rank = cuna.get_network(_table(), 0, [1e-12], community_flag=1)
    assert len(g) == 0 and len(nodes) == 0 and len(rank) == 0


def test_setup_finds_package():
    from setuptools import find_packages
    assert 'remics' in find_packages(os.path.join(ROOT, 'src'))


def test_copula_corr_recovers_latent_correlation_of_skewed_features():
    """Pearson r of lognormal features understates the copula correlation the null must use."""
    from remics import influence as infl
    rng = np.random.default_rng(2)
    L = np.linalg.cholesky(0.4 * np.eye(3) + 0.6)            # latent r = 0.6
    Z = np.exp(1.5 * rng.standard_normal((4000, 3)) @ L.T)
    Zs = eg.standardize(Z)
    off = lambda R: R[np.triu_indices(3, 1)]
    assert off(np.corrcoef(Zs.T)).mean() < 0.45               # attenuated Pearson r
    np.testing.assert_allclose(off(infl.copula_corr(Zs)), 0.6, atol=0.03)


def test_gaussian_null_zscore_warns(X):
    with pytest.warns(UserWarning, match='Gaussian marginals'):
        cumulants.get_cumulants(X, order=3, null='gaussian', transform='zscore', calibrate=2,
                                return_vectors=False)
    with warnings.catch_warnings():
        warnings.simplefilter('error')            # no warning for the recommended settings
        cumulants.get_cumulants(X, order=3, null='gaussian', transform='int', calibrate=2,
                                return_vectors=False)
