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
  * null='influence' (v0.3): T = k / se with se the influence-function (sandwich) SE of the
    estimator, valid without assuming a Gaussian copula.  The influence function accounts for
    estimating the transform: centering/scaling for transform='zscore', the whole marginal for
    transform='int' (Hermite correction; without it the SE of a rank-INT cumulant is up to 2.4x
    too large for correlated triples).  P is calibrated by a pooled Gaussian-copula null of T
    (calibrate='gaussian', default), a pooled bootstrap-t over resampled individuals
    ('bootstrap'; no copula assumption, conservative), or N(0,1) ('normal'; anti-conservative
    in the tails at n ~ 100).
    See remics.influence.
  * Multiple testing per order over all tuples tested (ResDF.attrs['n_tests']): Benjamini-
    Hochberg ('Q'), Benjamini-Yekutieli ('Q_BY', FDR under arbitrary dependence) and Holm
    ('P_Holm', FWER).
  * Missing values raise (v0.1 turned NaN cumulants into 0 or dropped them silently);
    missing='drop_samples' / 'drop_features'.
  * transform='int' applies a rank-based inverse normal transform (recommended for skewed,
    heavy-tailed omics; products of heavy-tailed features dominate higher-order cumulants).
  * Julia path: hard-coded 50 permutations, JULIA_NUM_THREADS never reaching Julia, scratch
    files written into the package directory, and a zero-sd guard that compared the Base
    function `denominator` to 0 (always false; the resulting NaN z were zeroed by fillna).
  * null='gaussian': calibrate=<int> crashed (order-2 histogram on the wrong grid) and the
    simulated null was always rank-INT'd, even for transform='zscore' (anti-conservative).
  * Removed the unused distutils import (removed from Python 3.12).
"""

__author__ = "Aritra Bose"
__copyright__ = "Copyright 2022, IBM Research"
__version__ = "0.3"
__maintainer__ = "Aritra Bose"
__email__ = "a.bose@ibm.com"
__status__ = "Development"

import os, math, subprocess, tempfile, warnings
from itertools import combinations
import numpy as np
import pandas as pd
import scipy.stats as ss

from . import engine as eg
from . import influence as infl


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


def _order_results(dat, o, null, n_iter, p_store, bootstrap, calibrate, seed, verbose,
                   transform='zscore', n_boot='auto'):
    n, p = dat.shape
    m = math.comb(p, o)
    if null == 'influence':
        cal = 'gaussian' if calibrate == 'auto' else calibrate
        if cal in (0, '0', None, False):
            cal = 'normal'
        tup, k, se, T, P, m, info = infl.test_order(dat, o, transform, cal, n_boot, p_store,
                                                    seed=seed + 101 * o, verbose=verbose)
        # report a normal-equivalent z of the calibrated P (sign of k); keep the raw T
        z = np.sign(k) * ss.norm.isf(np.clip(P, 1e-300, 1) / 2)
        if verbose:
            print(f'  order {o}: {m} groups tested, {len(k)} with P < {p_store}')
        return tup, k, np.zeros(len(k)), se, z, P, m, T, info
    if null == 'permutation':
        k = eg.all_cumulants(dat, o)
        mn, sd = eg.permutation_null(dat, o, n_iter=n_iter, seed=seed + o)
        with np.errstate(divide='ignore', invalid='ignore'):
            z = np.where(sd < 1e-12, 0.0, (k - mn) / sd)
        P = eg.p_from_z(z)
        keep = np.flatnonzero(P < p_store) if p_store < 1 else np.arange(m)
        tup = (np.stack(np.triu_indices(p, 1), 1)[keep] if o == 2 else eg.lex_tuples(p, o, keep))
        return tup, k[keep], mn[keep], sd[keep], z[keep], P[keep], m, z[keep], {}
    # null == 'gaussian': model z, Var(k) under the Gaussian-copula null from Isserlis' theorem;
    # orders 3-4 calibrated against a simulated null (see engine.null_tail)
    # order 2 always uses the exact t-test of r = 0: its null is independence, and a null simulated
    # with the observed correlation would contain the tested effect
    reps = 0 if o < 3 else (eg.auto_reps(m) if calibrate == 'auto' else int(calibrate))
    if reps > 0:
        tail, N = eg.null_tail(dat, o, reps, seed=seed + 77, transform=transform)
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
    return tup, k, mn, sd, z, P, m, z, {}


def _add_adjusted(ResDF, n_tests):
    """BH and BY q-values and Holm-adjusted P within each order (family = all groups of that
    order tested, including the ones not stored)."""
    for col in ('Q', 'Q_BY', 'P_Holm'):
        ResDF[col] = 1.0
    for o, m in n_tests.items():
        msk = (ResDF['order'] == o).values
        if o > 1 and msk.any():
            pv = ResDF.loc[msk, 'P'].values
            ResDF.loc[msk, 'Q'] = eg.adjust(pv, m, 'bh')
            ResDF.loc[msk, 'Q_BY'] = eg.adjust(pv, m, 'by')
            ResDF.loc[msk, 'P_Holm'] = eg.adjust(pv, m, 'holm')


def get_cumulants(feature_matrix,
                  n_iter=50,
                  n_threads=25,
                  combo_size=4,
                  verbose=0,
                  julia=0,
                  order=None,
                  null=None,
                  transform=None,
                  p_store=1.0,
                  bootstrap=False,
                  calibrate='auto',
                  min_order=1,
                  return_vectors=True,
                  n_boot='auto',
                  missing='raise',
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
    null           : default 'influence' ('permutation' when julia=1, the only null the Julia
                     path has).  v0.1 always used 'permutation'.
                     'permutation' (v0.1 null: full independence; not a test of the cumulant),
                     'gaussian' (cumulant = 0, SE from Isserlis' theorem under a Gaussian
                     copula), or 'influence' (cumulant = 0, studentized by the
                     influence-function SE of the estimator; see remics.influence).
    transform      : default 'int' for null='influence'/'gaussian', 'zscore' for 'permutation'.
                     'zscore' (v0.1) or 'int' (rank-based inverse normal, then z-score).
    p_store        : keep only groups with P < p_store (1.0 keeps all).
    bootstrap      : null='gaussian': replace the analytic null sd by a Gaussian-copula Monte
                     Carlo sd (n_iter draws per kept group); a check, not needed for validity.
    calibrate      : null='gaussian': simulated datasets for the empirical null of orders 3 and 4
                     ('auto': enough datasets for ~2e8 null groups, 1-1000; 0 = normal
                     approximation).  Order 2 always uses the exact t-test of r = 0.
                     null='influence': 'gaussian' (default via 'auto'; pooled Gaussian-copula
                     null of T, nominal in all simulated nulls incl. t4 copulas), 'bootstrap'
                     (pooled bootstrap-t; assumption-free but ~2-3x conservative at P = 1e-3)
                     or 'normal' (asymptotic N(0,1); anti-conservative at n ~ 100).
    missing        : 'raise' (default), 'drop_samples' or 'drop_features'.  v0.1 propagated NaN
                     into the cumulants and then replaced them by 0 (Julia path) or dropped the
                     groups silently (model scan).
    n_boot         : null='influence': resamples / simulated datasets of the calibration
                     ('auto': enough for ~2e8 pooled null tuples, 20-2000).
    min_order      : smallest group size reported (1 reproduces v0.1 output).
    return_vectors : also return per-sample vectors of the kept groups.
    seed           : random seed.

    Returns
    -------
    ResDF  : index = group ('a&b&c'); columns k_res, Mean, StdDev, Z, P, order, Q, Q_BY, P_Holm.
             null='influence': StdDev = influence-function SE of k_res, T = k_res / StdDev,
             Z = normal-equivalent z of the calibrated P.
             Q = Benjamini-Hochberg, Q_BY = Benjamini-Yekutieli q-values, P_Holm = Holm
             FWER-adjusted P, each within an order over all groups tested.
             ResDF.attrs['n_tests'] = {order: number of groups tested}.
    vec_df : column 'k' = group, then one column per individual (None if not requested).
    """
    if null is None:
        null = 'permutation' if julia else 'influence'
    if transform is None:
        transform = 'zscore' if null == 'permutation' else 'int'
    order = combo_size if order is None else order
    if order not in (2, 3, 4):
        raise ValueError('order must be 2, 3 or 4')
    if null not in ('permutation', 'gaussian', 'influence'):
        raise ValueError("null must be 'permutation', 'gaussian' or 'influence'")
    if any('&' in str(c) for c in feature_matrix.columns):
        raise ValueError("feature names must not contain '&' (used as the group separator)")
    try:
        import numba
        numba.set_num_threads(min(n_threads, numba.config.NUMBA_NUM_THREADS))
    except Exception:
        pass

    if feature_matrix.isna().values.any():
        if missing == 'drop_samples':
            feature_matrix = feature_matrix.dropna(axis=0)
        elif missing == 'drop_features':
            feature_matrix = feature_matrix.dropna(axis=1)
        else:
            bad = feature_matrix.columns[feature_matrix.isna().any()].tolist()
            raise ValueError(f'missing values in {len(bad)} features (e.g. {bad[:5]}); impute them or '
                             "pass missing='drop_samples' / 'drop_features'")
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
        warnings.warn("null='gaussian' with transform='zscore' assumes Gaussian marginals and rejects "
                      "for skewed or heavy-tailed features without any higher-order structure (FPR "
                      "~0.5 at 0.05 for lognormal data); use null='influence' (default) or "
                      "transform='int'", UserWarning, stacklevel=2)
    if null in ('gaussian', 'influence') and transform == 'zscore':
        dat = eg.standardize(dat)   # unit variance (ddof=0), as the analytic null variance assumes

    if julia:
        if null != 'permutation':
            raise ValueError("the Julia path implements null='permutation' only")
        res, vec = julia_cumulants(dat, cols, n_threads, order, n_iter, verbose)
        return res, vec

    rows, vecs, n_tests, calib = [], [], {}, {}
    if min_order <= 1:
        # first order: means of standardized features (0 by construction; reported for v0.1 parity)
        df1 = pd.DataFrame({'k_res': dat.mean(0), 'Mean': 0.0, 'StdDev': 0.0, 'Z': 0.0, 'P': 1.0,
                            'order': 1}, index=cols)
        if null == 'influence':
            df1['T'] = 0.0
        rows.append(df1); n_tests[1] = p
        if return_vectors:
            vecs.append(pd.DataFrame(dat.T, index=cols))
    for o in range(max(2, min_order), order + 1):
        tup, k, mn, sdv, z, P, m, T, info = _order_results(dat, o, null, n_iter, p_store, bootstrap,
                                                           calibrate, seed, verbose, transform, n_boot)
        n_tests[o] = m
        if info:
            calib[o] = {a: b for a, b in info.items() if a != 'tail'}
        keys = [_key(cols, t) for t in tup]
        d = pd.DataFrame({'k_res': k, 'Mean': mn, 'StdDev': sdv, 'Z': z, 'P': P, 'order': o}, index=keys)
        if null == 'influence':
            d['T'] = T
        rows.append(d)
        if return_vectors and len(tup):
            vecs.append(pd.DataFrame(_vectors(dat, np.asarray(tup), o), index=keys))
        if verbose:
            print(f'order {o}: {m} groups tested, {len(keys)} kept')

    ResDF = pd.concat(rows)
    ResDF.index.name = 'index'
    _add_adjusted(ResDF, n_tests)
    ResDF = ResDF.fillna(0)
    ResDF.attrs['n_tests'] = n_tests
    ResDF.attrs['null'] = null
    ResDF.attrs['transform'] = transform
    if calib:
        ResDF.attrs['calibration'] = calib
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
    _add_adjusted(res, {o: int((res['order'] == o).sum()) for o in range(2, order + 1)})
    res.index.name = 'index'
    vecs = [pd.DataFrame(dat.T, index=cols)]
    for o in range(2, order + 1):
        vecs.append(pd.DataFrame(_vectors(dat, tuples[o], o), index=res.index[res['order'] == o]))
    vec_df = pd.concat(vecs).reset_index()
    vec_df.columns = ['k'] + list(range(dat.shape[0]))
    return res, vec_df
