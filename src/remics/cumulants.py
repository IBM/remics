"""
Cumulants of redescription groups.

For standardized features the statistic of a group is
    order 2: E[ab]
    order 3: E[abc]
    order 4: E[abcd] - E[ab]E[cd] - E[ac]E[bd] - E[ad]E[bc]

Fixes relative to v0.1 (values of the statistic are unchanged):
  * combo_size / order 2 and 3 crashed (IndexError in the max-order branch); `order` was
    ignored by the Python path.  `order` now sets the maximum order on both paths.
  * The per-tuple Python loop (and storing a sample vector for every tuple) could not run on
    more than ~100 features.  Computation is vectorized in numba (remics.engine); `p_store`
    keeps only groups below a P threshold and `return_vectors` makes vectors optional.
  * null='permutation' (default, the v0.1 null: independent column permutations) tests full
    independence, so a correlated triple or quartet with no higher-order structure is called
    significant (FPR 0.13-0.22 at alpha=0.05 for correlated Gaussian quartets).
    null='gaussian' tests the cumulant itself (no structure beyond pairwise): z = k / sd0 with
    sd0 the exact standard deviation of the estimator under a Gaussian copula with the group's
    correlation matrix (Isserlis' theorem; order 3: Var = (1 + sum r^2 + 2 r_ab r_ac r_bc)/n).
    Order 2: exact t-test of r = 0.  Orders 3-4: the model z is not exactly normal at n ~ 300
    (order 4 heavy-tailed, order 3 conservative for correlated triples), so P comes from an
    empirical null simulated with the data's correlation matrix (calibrate).  (A studentized Wald z has null tails 2-13x too heavy at
    |z| = 4-5.5, and taking max(P_wald, P_bootstrap) is 5-10x conservative at P = 1e-5.)
  * Benjamini-Hochberg q-values per order ('Q') over all tuples tested (ResDF.attrs['n_tests']).
  * transform='int' applies a rank-based inverse normal transform (recommended for skewed,
    heavy-tailed omics; products of heavy-tailed features dominate higher-order cumulants).
  * Julia path: undefined `denominator` (crash), hard-coded 50 permutations, JULIA_NUM_THREADS
    never reaching Julia, and scratch files written into the package directory.
  * Removed the unused distutils import (removed from Python 3.12).
"""

__author__ = "Aritra Bose"
__copyright__ = "Copyright 2022, IBM Research"
__version__ = "0.2"
__maintainer__ = "Aritra Bose"
__email__ = "a.bose@ibm.com"
__status__ = "Development"

import os, math, subprocess, tempfile
from itertools import combinations
import numpy as np
import pandas as pd
import scipy.stats as ss

from . import engine as eg


def _key(cols, idx):
    return '&'.join(cols[i] for i in idx)


def _vectors(dat, tuples, order):
    """Per-sample vectors of each group (product; order 4 minus the pair-product constants)."""
    n = dat.shape[0]
    V = np.ones((len(tuples), n))
    for a in range(order):
        V *= dat[:, tuples[:, a]].T
    if order == 4:
        R = dat.T @ dat / n
        i, j, k, l = (tuples[:, a] for a in range(4))
        V -= (R[i, j] * R[k, l] + R[i, k] * R[j, l] + R[i, l] * R[j, k])[:, None]
    return V


def _order_results(dat, o, null, n_iter, p_store, bootstrap, calibrate, seed, verbose):
    n, p = dat.shape
    m = math.comb(p, o)
    if null == 'permutation':
        k = eg.all_cumulants(dat, o)
        mn, sd = eg.permutation_null(dat, o, n_iter=n_iter, seed=seed + o)
        with np.errstate(divide='ignore', invalid='ignore'):
            z = np.where(sd < 1e-12, 0.0, (k - mn) / sd)
        P = eg.p_from_z(z)
        keep = np.flatnonzero(P < p_store) if p_store < 1 else np.arange(m)
        tup = (np.stack(np.triu_indices(p, 1), 1)[keep] if o == 2 else eg.lex_tuples(p, o, keep))
        return tup, k[keep], mn[keep], sd[keep], z[keep], P[keep], m
    # null == 'gaussian': model z, Var(k) under the Gaussian-copula null from Isserlis' theorem;
    # orders 3-4 calibrated against a simulated null (see engine.null_tail)
    reps = (eg.auto_reps(m) if o >= 3 else 0) if calibrate == 'auto' else int(calibrate)
    if reps > 0:
        tail, N = eg.null_tail(dat, o, reps, seed=seed + 77)
        zt = min(eg.z_for_p(p_store, tail, N), ss.norm.isf(min(p_store, 1) / 2)) if p_store < 1 else 0.0
        tup, k, z, _, m = eg.scan(dat, o, 2 * ss.norm.sf(zt) if p_store < 1 else 1.0, stat='model')
        P = eg.calibrated_p(z, tail, N)
        if verbose:
            print(f'  order {o}: empirical null from {reps} simulated datasets ({N} null groups)')
    else:
        tup, k, z, _, m = eg.scan(dat, o, p_store, stat='model')
        P = eg.p_from_z(z)
    tup = np.asarray(tup, dtype=np.int64)
    keep = np.flatnonzero(P < p_store) if p_store < 1 else np.arange(len(k))
    tup, k, z, P = tup[keep], k[keep], z[keep], P[keep]
    z = np.sign(k) * ss.norm.isf(np.clip(P, 1e-300, 1) / 2)
    mn = np.zeros(len(k)); sd = np.abs(k / np.where(z == 0, np.inf, z))
    if bootstrap and o >= 3 and len(k):
        # optional Monte Carlo check of the analytic null sd (B = n_iter draws per group)
        zb, _ = eg.gaussian_copula_null(dat, tup, k, o, B=n_iter, seed=seed + 1000 * o)
        sd = np.abs(k / np.where(zb == 0, np.inf, zb))
        z = zb; P = eg.p_from_z(zb)
        keep = np.flatnonzero(P < p_store) if p_store < 1 else np.arange(len(k))
        tup, k, mn, sd, z, P = tup[keep], k[keep], mn[keep], sd[keep], z[keep], P[keep]
    if verbose:
        print(f'  order {o}: {m} groups tested, {len(k)} with P < {p_store}')
    return tup, k, mn, sd, z, P, m


def get_cumulants(feature_matrix,
                  n_iter=50,
                  n_threads=25,
                  combo_size=4,
                  verbose=0,
                  julia=0,
                  order=None,
                  null='permutation',
                  transform='zscore',
                  p_store=1.0,
                  bootstrap=False,
                  calibrate='auto',
                  min_order=1,
                  return_vectors=True,
                  seed=0):
    """
    Compute cumulants of all redescription groups up to `order` features.

    Parameters
    ----------
    feature_matrix : DataFrame, individuals in rows, features in columns.
    n_iter         : permutations (null='permutation') or bootstrap draws (null='gaussian').
    n_threads      : numba threads (and Julia threads).
    combo_size     : maximum group size (kept for backward compatibility; `order` wins if given).
    verbose        : print progress.
    julia          : use the Julia implementation (permutation null only).
    order          : maximum group size (2, 3 or 4).
    null           : 'permutation' (v0.1 null, full independence) or 'gaussian'
                     (cumulant = 0, i.e. no structure beyond lower orders).
    transform      : 'zscore' (v0.1) or 'int' (rank-based inverse normal, then z-score).
    p_store        : keep only groups with P < p_store (1.0 keeps all).
    bootstrap      : null='gaussian': replace the analytic null sd by a Gaussian-copula Monte
                     Carlo sd (n_iter draws per kept group); a check, not needed for validity.
    calibrate      : null='gaussian': simulated datasets for the empirical null ('auto': orders 3
                     and 4, enough datasets for ~2e8 null groups, 1-1000; 0 = normal approximation).
    min_order      : smallest group size reported (1 reproduces v0.1 output).
    return_vectors : also return per-sample vectors of the kept groups.
    seed           : random seed.

    Returns
    -------
    ResDF  : index = group ('a&b&c'); columns k_res, Mean, StdDev, Z, P, order, Q.
             ResDF.attrs['n_tests'] = {order: number of groups tested}.
    vec_df : column 'k' = group, then one column per individual (None if not requested).
    """
    order = combo_size if order is None else order
    if order not in (2, 3, 4):
        raise ValueError('order must be 2, 3 or 4')
    if null not in ('permutation', 'gaussian'):
        raise ValueError("null must be 'permutation' or 'gaussian'")
    if any('&' in str(c) for c in feature_matrix.columns):
        raise ValueError("feature names must not contain '&' (used as the group separator)")
    try:
        import numba
        numba.set_num_threads(min(n_threads, numba.config.NUMBA_NUM_THREADS))
    except Exception:
        pass

    sd = feature_matrix.std(axis=0)
    X = feature_matrix[[c for c in sd.index if abs(sd[c]) > 1e-8]]
    cols = [str(c) for c in X.columns]
    if transform == 'int':
        dat = eg.rank_int(X.to_numpy())
    elif transform == 'zscore':
        dat = ((X - X.mean(axis=0)) / X.std(axis=0)).to_numpy()
    else:
        raise ValueError("transform must be 'zscore' or 'int'")
    dat = np.ascontiguousarray(dat, dtype=np.float64)
    n, p = dat.shape
    if null == 'gaussian' and transform == 'zscore':
        dat = eg.standardize(dat)   # unit variance (ddof=0), as the analytic null variance assumes

    if julia:
        if null != 'permutation':
            raise ValueError("the Julia path implements null='permutation' only")
        res, vec = julia_cumulants(dat, cols, n_threads, order, n_iter, verbose)
        return res, vec

    rows, vecs, n_tests = [], [], {}
    if min_order <= 1:
        # first order: means of standardized features (0 by construction; reported for v0.1 parity)
        df1 = pd.DataFrame({'k_res': dat.mean(0), 'Mean': 0.0, 'StdDev': 0.0, 'Z': 0.0, 'P': 1.0,
                            'order': 1}, index=cols)
        rows.append(df1); n_tests[1] = p
        if return_vectors:
            vecs.append(pd.DataFrame(dat.T, index=cols))
    for o in range(max(2, min_order), order + 1):
        tup, k, mn, sdv, z, P, m = _order_results(dat, o, null, n_iter, p_store, bootstrap, calibrate, seed, verbose)
        n_tests[o] = m
        keys = [_key(cols, t) for t in tup]
        rows.append(pd.DataFrame({'k_res': k, 'Mean': mn, 'StdDev': sdv, 'Z': z, 'P': P,
                                  'order': o}, index=keys))
        if return_vectors and len(tup):
            vecs.append(pd.DataFrame(_vectors(dat, np.asarray(tup), o), index=keys))
        if verbose:
            print(f'order {o}: {m} groups tested, {len(keys)} kept')

    ResDF = pd.concat(rows)
    ResDF.index.name = 'index'
    ResDF['Q'] = 1.0
    for o, m in n_tests.items():
        msk = (ResDF['order'] == o).values
        if o > 1 and msk.any():
            ResDF.loc[msk, 'Q'] = eg.bh(ResDF.loc[msk, 'P'].values, m)
    ResDF = ResDF.fillna(0)
    ResDF.attrs['n_tests'] = n_tests
    vec_df = None
    if return_vectors:
        vec_df = pd.concat(vecs)
        vec_df.index.name = 'k'
        vec_df = vec_df.reset_index()
        vec_df.columns = ['k'] + list(range(n))
    return ResDF, vec_df


def julia_cumulants(dat, cols, n_threads, order, n_iter, verbose=0):
    """Permutation-null cumulants with the Julia implementation (Cumulants.jl)."""
    jl = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'cumulants.jl')
    with tempfile.TemporaryDirectory() as tmp:
        tmp = tmp + os.sep
        np.save(tmp + 'julia_dat.npy', dat)
        env = dict(os.environ, JULIA_NUM_THREADS=str(n_threads))
        cmd = ['julia', jl, tmp, str(order), str(n_iter)]
        if verbose:
            print('running:', ' '.join(cmd))
        r = subprocess.run(cmd, env=env, capture_output=True, text=True)
        if r.returncode != 0:
            raise RuntimeError('Julia cumulants failed:\n' + r.stderr)
        out = np.load(tmp + 'julia_cumulants.npz')
        v, mn, sd, z = (np.ravel(out[f'arr_{i}']) for i in range(4))
    labels = list(cols)
    orders = [1] * len(cols)
    tuples = {}
    for o in range(2, order + 1):
        t = list(combinations(range(len(cols)), o))
        tuples[o] = np.array(t)
        labels += ['&'.join(cols[i] for i in tt) for tt in t]
        orders += [o] * len(t)
    res = pd.DataFrame({'k_res': v, 'Mean': mn, 'StdDev': sd, 'Z': z}, index=labels)
    res['P'] = eg.p_from_z(res['Z'].values)
    res['order'] = orders
    res['Q'] = 1.0
    for o in range(2, order + 1):
        msk = (res['order'] == o).values
        res.loc[msk, 'Q'] = eg.bh(res.loc[msk, 'P'].values)
    res.index.name = 'index'
    vecs = [pd.DataFrame(dat.T, index=cols)]
    for o in range(2, order + 1):
        vecs.append(pd.DataFrame(_vectors(dat, tuples[o], o), index=res.index[res['order'] == o]))
    vec_df = pd.concat(vecs).reset_index()
    vec_df.columns = ['k'] + list(range(dat.shape[0]))
    return res, vec_df
