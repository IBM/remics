"""Tests for the influence-function SE, its calibration and multiple-testing adjustment."""
import itertools
import math
import os
import sys

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', 'src'))
from remics import cumulants, engine as eg, influence as infl  # noqa: E402


@pytest.fixture(scope='module')
def data():
    rng = np.random.default_rng(1)
    n, p = 80, 9
    X = rng.standard_normal((n, p)) @ rng.standard_normal((p, p)) * 0.5 + rng.standard_normal((n, p))
    X[:, 2] += X[:, 0] * X[:, 1]
    return X


@pytest.mark.parametrize('order', [2, 3, 4])
def test_zscore_matches_pearson_wald(data, order):
    Z = infl.transform_matrix(data, 'zscore')
    tup = np.array(list(itertools.combinations(range(Z.shape[1]), order)))
    K, S, T = infl.evaluate(Z, tup, order, 'zscore')
    Kw, Zw = eg.evaluate(Z, tup, order, stat='wald')
    assert np.allclose(K, Kw, atol=1e-12)
    assert np.allclose(T, Zw, atol=1e-10)


def test_int_order3_reference(data):
    Z = infl.transform_matrix(data, 'int')
    n = Z.shape[0]
    a, b, c = Z[:, 0], Z[:, 1], Z[:, 2]
    R = Z.T @ Z / n
    k = (a * b * c).mean()
    psi = a * b * c - R[1, 2] * a - R[0, 2] * b - R[0, 1] * c - k / 2 * (a * a + b * b + c * c - 3)
    for x, y, w in ((a, b, c), (b, a, c), (c, a, b)):
        psi -= ((x * x - 1) * y * w).mean() / 6 * (x ** 3 - 3 * x)
    se = np.sqrt(((psi - psi.mean()) ** 2).sum() / (n * (n - 1)))
    K, S, _ = infl.evaluate(Z, [[0, 1, 2]], 3, 'int')
    assert np.isclose(K[0], k) and np.isclose(S[0], se)


@pytest.mark.parametrize('order', [2, 3, 4])
def test_scan_enumerates_all_tuples(data, order):
    Z = infl.transform_matrix(data, 'int')
    tup, k, T, se, hist, m = infl.scan(Z, order, 'int')
    ref = np.array(list(itertools.combinations(range(Z.shape[1]), order)))
    assert m == len(ref) == len(tup) == hist.sum()
    o = np.lexsort(tup.T[::-1])
    assert (tup[o] == ref).all()
    K, S, _ = infl.evaluate(Z, ref, order, 'int')
    assert np.allclose(k[o], K) and np.allclose(se[o], S)


def test_int_se_correct_for_correlated_gaussian_triple():
    """Pearson IF overstates the SE of a rank-INT cumulant for correlated triples; the
    Hermite-corrected IF matches the Monte Carlo SD."""
    rng = np.random.default_rng(2)
    n, r = 400, 0.8
    L = np.linalg.cholesky(np.full((3, 3), r) + (1 - r) * np.eye(3))
    K, S, S1 = [], [], []
    G, D, C = np.empty(n), np.empty((3, n)), np.empty((3, 4))
    for _ in range(400):
        Z = infl.transform_matrix(rng.standard_normal((n, 3)) @ L.T, 'int')
        R = Z.T @ Z / n
        ZT = np.ascontiguousarray(Z.T)
        HE = infl.hermite_table(ZT)
        k, s = infl.if_stat(ZT, HE, R, np.arange(3), 3, 2, G, D, C)
        _, s1 = infl.if_stat(ZT, HE, R, np.arange(3), 3, 1, G, D, C)
        K.append(k); S.append(s); S1.append(s1)
    sd = np.std(K)
    assert abs(np.sqrt(np.mean(np.square(S))) / sd - 1) < 0.15
    assert np.sqrt(np.mean(np.square(S1))) / sd > 1.6


def test_adjust_matches_statsmodels():
    sm = pytest.importorskip('statsmodels.stats.multitest')
    rng = np.random.default_rng(3)
    p = np.concatenate([rng.uniform(size=300), rng.uniform(0, 1e-4, 20)])
    for mine, theirs in (('bh', 'fdr_bh'), ('by', 'fdr_by'), ('holm', 'holm'), ('bonferroni', 'bonferroni')):
        assert np.allclose(eg.adjust(p, None, mine), sm.multipletests(p, method=theirs)[1])


def test_adjust_truncated_storage():
    rng = np.random.default_rng(4)
    p = np.concatenate([rng.uniform(size=5000), rng.uniform(0, 1e-3, 50)])
    p_store = 0.01
    s = p < p_store
    for method in ('bh', 'by', 'holm', 'bonferroni'):
        full = eg.adjust(p, None, method)[s]
        trunc = eg.adjust(p[s], len(p), method)
        exact = full < p_store if method == 'bh' else np.ones(s.sum(), bool)
        if method == 'by':
            exact = full < p_store * np.sum(1 / np.arange(1, len(p) + 1))
        assert np.allclose(full[exact], trunc[exact])
        assert (trunc >= full - 1e-15).all()


def test_nan_statistic_is_never_significant():
    tail = np.append(np.cumsum(np.ones(len(eg.FINE) - 1)[::-1])[::-1], 0)
    P = eg.calibrated_p(np.array([np.nan, 0.0, 100.0]), tail, 1000)
    assert P[0] == 1.0 and P[2] < P[1]


def test_get_cumulants_influence(data):
    df = pd.DataFrame(data, columns=[f'g{i}' for i in range(data.shape[1])])
    res, vec = cumulants.get_cumulants(df, order=3, null='influence', transform='int',
                                       n_boot=30, n_threads=4)
    for col in ('k_res', 'StdDev', 'T', 'Z', 'P', 'Q', 'Q_BY', 'P_Holm'):
        assert col in res
    r3 = res[res.order == 3]
    assert len(r3) == math.comb(9, 3) == res.attrs['n_tests'][3]
    assert (r3.Q_BY >= r3.Q - 1e-15).all() and (r3.P_Holm >= r3.Q - 1e-15).all()
    assert r3.loc['g0&g1&g2', 'P'] < 0.01           # planted x2 += x0 * x1
    assert vec.shape[0] == len(res)


def test_get_cumulants_missing_values(data):
    df = pd.DataFrame(data.copy(), columns=[f'g{i}' for i in range(data.shape[1])])
    df.iloc[0, 3] = np.nan
    with pytest.raises(ValueError, match='missing values'):
        cumulants.get_cumulants(df, order=3, null='influence', calibrate='normal')
    res, _ = cumulants.get_cumulants(df, order=3, null='influence', calibrate='normal',
                                     missing='drop_features', return_vectors=False)
    assert not any('g3' in i for i in res.index)


# ----------------------------------------------------------------------------- bug-hunt regressions

def test_p_store_consistent_with_full(data):
    """Truncated storage must give the same P for the kept groups (same seed)."""
    Z = infl.transform_matrix(data, 'int')
    t1, k1, s1, T1, P1, m1, _ = infl.test_order(Z, 3, 'int', 'gaussian', 40, 1.0, seed=5)
    t2, k2, s2, T2, P2, m2, _ = infl.test_order(Z, 3, 'int', 'gaussian', 40, 0.05, seed=5)
    full = {tuple(t): p for t, p in zip(map(tuple, t1), P1)}
    assert m1 == m2
    assert {t for t, p in full.items() if p < 0.05} == set(map(tuple, t2))
    assert all(np.isclose(full[tuple(t)], p) for t, p in zip(t2, P2))


def test_histogram_counts_every_tuple(data):
    Z = infl.transform_matrix(data, 'int')
    for order in (3, 4):
        _, _, _, _, h, m = infl.scan(Z, order, 'int', z_keep=np.inf)
        assert h.sum() == m == math.comb(Z.shape[1], order)


def test_calibrated_p_monotone_in_abs_t(data):
    Z = infl.transform_matrix(data, 'int')
    tup, k, se, T, P, m, _ = infl.test_order(Z, 3, 'int', 'gaussian', 30, 1.0, seed=1)
    o = np.argsort(np.abs(T))
    assert (np.diff(P[o]) <= 1e-15).all()


def test_order4_end_to_end(data):
    df = pd.DataFrame(data[:, :7], columns=[f'g{i}' for i in range(7)])
    res, _ = cumulants.get_cumulants(df, order=4, null='influence', transform='int', n_boot=20,
                                     return_vectors=False, n_threads=4)
    r4 = res[res.order == 4]
    assert len(r4) == math.comb(7, 4)
    Z = infl.transform_matrix(df.to_numpy(), 'int')
    tup = [[int(x[1:]) for x in i.split('&')] for i in r4.index]
    K, S, _ = infl.evaluate(Z, tup, 4, 'int')
    assert np.allclose(K, r4.k_res.values) and np.allclose(S, r4.StdDev.values)


def test_tied_marginals_null_reproduces_ties_and_correlation():
    """Zero-inflated features: the Gaussian-copula null must keep the observed tie structure
    (marginal matching) and the observed correlation (latent correlation)."""
    rng = np.random.default_rng(6)
    n, p = 120, 6
    L = np.linalg.cholesky(np.full((p, p), 0.6) + 0.4 * np.eye(p))
    G = rng.standard_normal((n, p)) @ L.T
    X = np.where(G < np.quantile(G, 0.6, axis=0), 0.0, np.exp(G))
    Z = infl.transform_matrix(X, 'int')
    R_lat = infl.latent_corr(Z, seed=0)
    assert (R_lat[np.triu_indices(p, 1)] > np.corrcoef(Z.T)[np.triu_indices(p, 1)]).all()
    # simulate one tied null dataset the way gaussian_tail does and compare correlations
    w, V = np.linalg.eigh(R_lat)
    Gs = rng.standard_normal((20000, p)) @ (V * np.sqrt(np.clip(w, 0, None))).T
    r = np.argsort(np.argsort(Gs, axis=0), axis=0)
    Y = np.sort(Z, axis=0)[(r * n) // 20000, np.arange(p)[None, :]]
    assert np.abs(np.corrcoef(Y.T) - np.corrcoef(Z.T)).max() < 0.05
    tail, N = infl.gaussian_tail(Z, 3, 5, 'int', seed=0)
    assert N == 5 * math.comb(p, 3) and tail[0] == N


def test_constant_feature_dropped():
    rng = np.random.default_rng(7)
    df = pd.DataFrame(rng.standard_normal((50, 5)), columns=list('abcde'))
    df['k'] = 1.0
    res, _ = cumulants.get_cumulants(df, order=3, null='influence', calibrate='normal',
                                     return_vectors=False)
    assert not any('k' in i.split('&') for i in res.index)


def test_order2_gaussian_null_is_independence():
    """Order 2: strongly correlated pairs must be significant (null = independence), and
    the null must stay nominal for independent features."""
    rng = np.random.default_rng(8)
    n = 150
    x = rng.standard_normal((n, 6))
    x[:, 1] = x[:, 0] + 0.5 * rng.standard_normal(n)          # r ~ 0.9
    Z = infl.transform_matrix(x, 'int')
    tup, k, se, T, P, m, _ = infl.test_order(Z, 2, 'int', 'gaussian', 400, 1.0, seed=0)
    d = {tuple(t): p for t, p in zip(map(tuple, tup), P)}
    assert d[(0, 1)] < 1e-3
    tail, N = infl.gaussian_tail(Z, 2, 400, 'int', seed=1)
    # fraction of null |T| above 1.96 is ~5% (independence), not inflated by the planted pair
    i = np.searchsorted(eg.FINE, 1.96)
    assert 0.03 < tail[i] / N < 0.08
