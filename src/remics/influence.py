"""
Influence-function (sandwich) standard errors for Remics cumulants, and resampling
calibration of the studentized statistic T = k / se.

Statistic (standardized features a, b, c, d):
    k2 = E[ab],   k3 = E[abc],   k4 = E[abcd] - E[ab]E[cd] - E[ac]E[bd] - E[ad]E[bc]

Influence function
------------------
Write the linearized per-sample kernel as g (order 2: ab, order 3: abc, order 4:
abcd - sum over the three pairings of r_cd*ab + r_ab*cd).  The features are estimated
transforms of the raw data, and estimating the transform adds one correction per feature:

    psi_s = g_s - mean(g) - sum_a C_a(Z_sa),
    C_a(z) = int^z E[d_a g | Z_a = t] dt  ~=  sum_{h=0..H} c_{a,h} He_{h+1}(z) / (h+1),
    c_{a,h} = E[d_a g * He_h(Z_a)] / h!                       (He_h: Hermite polynomials)

* transform='zscore' (estimated mean and sd): exactly H = 1.  For order 3 this is
      psi = abc - k - r_bc a - r_ac b - r_ab c - (k/2) sum_a (a^2 - 1),
  i.e. the influence function of the proposal plus the scale term that vanishes when k = 0.
* transform='int' (rank-based inverse normal; the whole marginal distribution is estimated):
  the correction is the full integral.  Truncating at H = order - 1 is exact under a Gaussian
  copula; for order 3 it adds -(1/3) sum_a c_{a,2} He_3(a), c_{a,2} = (E[a^2 bc] - r_bc)/2
  (= r_ab r_ac under a Gaussian copula).  Without it the SE of a rank-INT cumulant is
  inflated by up to 2.4x for correlated triples (r = 0.8) and the test loses its power.

se = sqrt(sum_s (psi_s - mean psi)^2 / (n (n - 1))).  The SE is valid whether or not k = 0
(it is the delta-method SE of the estimator), so it can also be used for confidence intervals.

Calibration
-----------
T = k / se is asymptotically N(0, 1) under H0: k = 0, but at n ~ 100 its tails are heavy
(studentized means of products of 3-4 variables): P(|T| > 3.29) is ~4x the nominal 1e-3 even
for independent Gaussian features.  Multiple-testing thresholds over 10^5-10^7 tuples live at
|T| ~ 5-6, so the normal approximation is not usable for discovery.  Two calibrations:

* 'bootstrap': bootstrap-t.  Individuals are resampled, the transform is re-applied
  and T* = (k* - k) / se* is computed for every tuple; the |T*| of all tuples and resamples are
  pooled into one null distribution (T is approximately pivotal, which is what justifies
  pooling).  Makes no distributional assumption about the copula.
* 'gaussian' (default): T of every tuple in datasets simulated from a Gaussian copula with
  the observed correlation matrix.  Because T is studentized with the IF SE, this only has to
  correct the small-n shape of T; in simulation (n = 50-200, Gaussian, t4-elliptical and
  skewed-marginal nulls) it is nominal at P = 0.05, 1e-3 and 1e-4, while the bootstrap-t is
  valid but 2-3x conservative at 1e-3 and rarely rejects at 1e-4 (remics-audit/sim).

P = (1 + #{null |T| >= |T_obs|}) / (N + 1) on a fine |T| grid (lower grid edge: conservative).
"""
import math
import numpy as np
import numba as nb
import scipy.stats as ss

from . import engine as eg

FINE = eg.FINE


# ----------------------------------------------------------------------------- kernels

@nb.njit(cache=True, inline='always')
def _he(x, h):
    """Probabilists' Hermite polynomial He_h(x), h = 0..4."""
    if h == 0:
        return 1.0
    if h == 1:
        return x
    if h == 2:
        return x * x - 1.0
    if h == 3:
        return x * x * x - 3.0 * x
    x2 = x * x
    return x2 * x2 - 6.0 * x2 + 3.0


@nb.njit(cache=True)
def _cum(ZT, R, idx, order):
    """Cumulant of the group idx (ZT: standardized features in rows, p x n)."""
    n = ZT.shape[1]
    s = 0.0
    for t in range(n):
        pr = 1.0
        for a in range(order):
            pr *= ZT[idx[a], t]
        s += pr
    k = s / n
    if order == 4:
        i, j, l, m = idx[0], idx[1], idx[2], idx[3]
        k -= R[i, j] * R[l, m] + R[i, l] * R[j, m] + R[i, m] * R[j, l]
    return k


# complement pair of each partner for order 4 (positions within the 4-tuple):
# for feature a and partner b, (c, d) is the complementary pair
_COMP4 = np.array([[[-1, -1], [2, 3], [1, 3], [1, 2]],
                   [[2, 3], [-1, -1], [0, 3], [0, 2]],
                   [[1, 3], [0, 3], [-1, -1], [0, 1]],
                   [[1, 2], [0, 2], [0, 1], [-1, -1]]], dtype=np.int64)
_FACT = np.array([1.0, 1.0, 2.0, 6.0, 24.0])


def hermite_table(ZT):
    """He_0..He_4 of every feature: array (p, 5, n)."""
    x = np.asarray(ZT, dtype=np.float64)
    x2 = x * x
    return np.ascontiguousarray(np.stack([np.ones_like(x), x, x2 - 1, x2 * x - 3 * x,
                                          x2 * x2 - 6 * x2 + 3], axis=1))


@nb.njit(cache=True)
def if_stat(ZT, HE, R, idx, order, H, G, D, coef):
    """(cumulant, influence-function SE) of the group idx.
    ZT: standardized features (p, n); HE: hermite_table(ZT); R: correlation matrix.
    H: highest Hermite order of the marginal correction (1: z-scored; order-1: rank-INT).
    G (n,), D (order, n), coef (order, >= H + 1): work buffers."""
    n = ZT.shape[1]
    s = 0.0
    if order == 3:
        za, zb, zc = ZT[idx[0]], ZT[idx[1]], ZT[idx[2]]
        for t in range(n):
            ab = za[t] * zb[t]
            g = ab * zc[t]
            G[t] = g
            s += g
            D[0, t] = zb[t] * zc[t]
            D[1, t] = za[t] * zc[t]
            D[2, t] = ab
        k = s / n
    elif order == 2:
        za, zb = ZT[idx[0]], ZT[idx[1]]
        for t in range(n):
            g = za[t] * zb[t]
            G[t] = g
            s += g
            D[0, t] = zb[t]
            D[1, t] = za[t]
        k = s / n
    else:
        za, zb, zc, zd = ZT[idx[0]], ZT[idx[1]], ZT[idx[2]], ZT[idx[3]]
        rab, rac, rad = R[idx[0], idx[1]], R[idx[0], idx[2]], R[idx[0], idx[3]]
        rbc, rbd, rcd = R[idx[1], idx[2]], R[idx[1], idx[3]], R[idx[2], idx[3]]
        for t in range(n):
            a, b, c, d = za[t], zb[t], zc[t], zd[t]
            pr = a * b * c * d
            s += pr
            # linearized kernel: abcd - sum over pairings (r_cd ab + r_ab cd)
            G[t] = pr - (rcd * a * b + rab * c * d) - (rbd * a * c + rac * b * d) \
                - (rbc * a * d + rad * b * c)
            # partials: product of the other three minus the pair terms containing the feature
            D[0, t] = b * c * d - rcd * b - rbd * c - rbc * d
            D[1, t] = a * c * d - rcd * a - rad * c - rac * d
            D[2, t] = a * b * d - rbd * a - rad * b - rab * d
            D[3, t] = a * b * c - rbc * a - rac * b - rab * c
        k = s / n - (rab * rcd + rac * rbd + rad * rbc)
    # Hermite coefficients of E[d_a g | Z_a]
    for a in range(order):
        Ha = HE[idx[a]]
        Da = D[a]
        for h in range(H + 1):
            s = 0.0
            Hh = Ha[h]
            for t in range(n):
                s += Da[t] * Hh[t]
            coef[a, h] = s / n / _FACT[h]
    # psi = g - sum_a sum_h c_ah He_{h+1}(Z_a) / (h + 1), accumulated into G
    for a in range(order):
        Ha = HE[idx[a]]
        for h in range(H + 1):
            w = coef[a, h] / (h + 1.0)
            Hh = Ha[h + 1]
            for t in range(n):
                G[t] -= w * Hh[t]
    s1 = 0.0
    s2 = 0.0
    for t in range(n):
        s1 += G[t]
        s2 += G[t] * G[t]
    var = (s2 - s1 * s1 / n) / (n * (n - 1.0))
    se = math.sqrt(var) if var > 0 else 0.0
    return k, se


@nb.njit(parallel=True, cache=True)
def _scan_if(ZT, HE, R, Z0T, R0, pairs, order, H, boot, z_keep, edges, mode, offsets,
             out_t, out_k, out_z, out_s, nchunk):
    """Scan every tuple (enumerated by its first two indices).
    boot = 0: T = k / se.  boot = 1: T* = (k(Z) - k(Z0)) / se(Z) (bootstrap-t; Z is a
    resample, Z0 the original data).  mode 0: count kept tuples and |T| histogram; mode 1: fill.
    Pairs are processed in nchunk contiguous chunks, each with its own histogram row, so the
    histogram memory is nchunk x bins (not pairs x bins)."""
    p, n = ZT.shape
    P = pairs.shape[0]
    nb_ = edges.shape[0] - 1
    counts = np.zeros(P, np.int64)
    hist = np.zeros((nchunk, nb_), np.int64)
    for ch in nb.prange(nchunk):
        q0 = (P * ch) // nchunk
        q1 = (P * (ch + 1)) // nchunk
        G = np.empty(n)
        D = np.empty((order, n))
        coef = np.empty((order, H + 1))
        idx = np.empty(order, np.int64)
        for q in range(q0, q1):
            i, j = pairs[q, 0], pairs[q, 1]
            idx[0] = i
            idx[1] = j
            c = 0
            for k in range(j + 1, p):
                lmin = k + 1 if order == 4 else k
                lmax = p if order == 4 else k + 1
                for l in range(lmin, lmax):
                    idx[2] = k
                    if order == 4:
                        idx[3] = l
                    kv, se = if_stat(ZT, HE, R, idx, order, H, G, D, coef)
                    k0 = _cum(Z0T, R0, idx, order) if boot == 1 else 0.0
                    z = (kv - k0) / se if se > 1e-300 else 0.0
                    az = abs(z)
                    if mode == 0:
                        hist[ch, eg._zbin(az, edges)] += 1
                    if az >= z_keep:
                        if mode == 1:
                            o = offsets[q] + c
                            for a in range(order):
                                out_t[o, a] = idx[a]
                            out_k[o] = kv
                            out_z[o] = z
                            out_s[o] = se
                        c += 1
            counts[q] = c
    return counts, hist


def hermite_order(order, transform):
    """Truncation of the marginal correction: 1 for z-scored features, order - 1 for rank-INT."""
    if transform == 'zscore':
        return 1
    if transform == 'int':
        return max(1, order - 1)
    raise ValueError("transform must be 'zscore' or 'int'")


def scan(Z, order, transform='int', z_keep=0.0, edges=None, Z0=None):
    """T = k / se for every tuple of the given order among the columns of Z.

    Returns (tuples [T, order], k, T, se, |T| histogram on `edges`, m tested) for the tuples
    with |T| >= z_keep.  With Z0 given, Z is a bootstrap resample and the statistic is the
    bootstrap-t (k(Z) - k(Z0)) / se(Z); only the histogram is meaningful then."""
    Z = np.ascontiguousarray(Z, dtype=np.float64)
    n, p = Z.shape
    E = FINE if edges is None else np.asarray(edges, dtype=np.float64)
    H = hermite_order(order, transform)
    if p < order:
        return (np.zeros((0, order), np.int64), np.zeros(0), np.zeros(0), np.zeros(0),
                np.zeros(len(E) - 1, np.int64), 0)
    R = Z.T @ Z / n
    ZT = np.ascontiguousarray(Z.T)
    HE = hermite_table(ZT)
    boot = Z0 is not None
    Z0T = np.ascontiguousarray((Z0 if boot else Z[:1]).T, dtype=np.float64)
    R0 = Z0T @ Z0T.T / Z0T.shape[1] if boot else R
    if order == 2:
        return _scan_order2(ZT, HE, R, Z0T, R0, H, boot, z_keep, E)
    pairs = np.array([(i, j) for i in range(p) for j in range(i + 1, p)], dtype=np.int64)
    dt = np.zeros((1, order), np.int64)
    df = np.zeros(1)
    off0 = np.zeros(len(pairs), np.int64)
    nchunk = int(min(len(pairs), 8 * nb.get_num_threads()))
    counts, hist = _scan_if(ZT, HE, R, Z0T, R0, pairs, order, H, int(boot), z_keep, E, 0, off0,
                            dt, df, df, df, nchunk)
    T = int(counts.sum())
    m = math.comb(p, order)
    out_t = np.zeros((max(T, 1), order), np.int64)
    out_k, out_z, out_s = np.zeros(max(T, 1)), np.zeros(max(T, 1)), np.zeros(max(T, 1))
    if T > 0 and not boot:
        offsets = np.concatenate([[0], np.cumsum(counts)[:-1]]).astype(np.int64)
        _scan_if(ZT, HE, R, Z0T, R0, pairs, order, H, 0, z_keep, E, 1, offsets, out_t, out_k, out_z,
                 out_s, nchunk)
    return out_t[:T], out_k[:T], out_z[:T], out_s[:T], hist.sum(0), m


@nb.njit(parallel=True, cache=True)
def _pairs_if(ZT, HE, R, Z0T, R0, I, J, H, boot):
    T = I.shape[0]
    n = ZT.shape[1]
    K = np.zeros(T)
    S = np.zeros(T)
    Zs = np.zeros(T)
    for q in nb.prange(T):
        G = np.empty(n)
        D = np.empty((2, n))
        coef = np.empty((2, H + 1))
        idx = np.empty(2, np.int64)
        idx[0] = I[q]
        idx[1] = J[q]
        kv, se = if_stat(ZT, HE, R, idx, 2, H, G, D, coef)
        k0 = _cum(Z0T, R0, idx, 2) if boot == 1 else 0.0
        K[q] = kv
        S[q] = se
        Zs[q] = (kv - k0) / se if se > 1e-300 else 0.0
    return K, Zs, S


def _scan_order2(ZT, HE, R, Z0T, R0, H, boot, z_keep, E):
    p = ZT.shape[0]
    I, J = (a.astype(np.int64) for a in np.triu_indices(p, 1))
    K, T, S = _pairs_if(ZT, HE, R, Z0T, R0, I, J, H, int(boot))
    hist = np.histogram(np.abs(T), bins=E)[0]
    keep = np.abs(T) >= z_keep
    tup = np.stack([I, J], 1)[keep]
    return tup, K[keep], T[keep], S[keep], hist, len(K)


@nb.njit(parallel=True, cache=True)
def _eval_if(ZT, HE, R, tuples, order, H):
    T = tuples.shape[0]
    n = ZT.shape[1]
    K = np.zeros(T)
    S = np.zeros(T)
    for q in nb.prange(T):
        G = np.empty(n)
        D = np.empty((order, n))
        coef = np.empty((order, H + 1))
        idx = tuples[q].copy()
        K[q], S[q] = if_stat(ZT, HE, R, idx, order, H, G, D, coef)
    return K, S


def evaluate(Z, tuples, order, transform='int'):
    """(k, se, T) for given tuples (global column indices of standardized Z)."""
    Z = np.ascontiguousarray(Z, dtype=np.float64)
    tuples = np.ascontiguousarray(np.sort(np.asarray(tuples, dtype=np.int64), axis=1))
    if len(tuples) == 0:
        return np.zeros(0), np.zeros(0), np.zeros(0)
    R = Z.T @ Z / Z.shape[0]
    ZT = np.ascontiguousarray(Z.T)
    K, S = _eval_if(ZT, hermite_table(ZT), R, tuples, order, hermite_order(order, transform))
    with np.errstate(divide='ignore', invalid='ignore'):
        T = np.where(S > 1e-300, K / S, 0.0)
    return K, S, T


# ----------------------------------------------------------------------------- calibration

def transform_matrix(X, transform):
    if transform == 'int':
        return eg.rank_int(X)
    return eg.standardize(np.asarray(X, dtype=np.float64))


def bootstrap_tail(Z, order, B, transform='int', seed=0, edges=None):
    """Pooled bootstrap-t null of |T|: individuals resampled, transform re-applied,
    T* = (k* - k) / se* for every tuple.  Returns (tail counts on FINE, N)."""
    Z = np.ascontiguousarray(Z, dtype=np.float64)
    n = Z.shape[0]
    rng = np.random.default_rng(seed)
    E = FINE if edges is None else edges
    Hc = np.zeros(len(E) - 1, np.int64)
    N = 0
    for b in range(B):
        Zb = transform_matrix(Z[rng.integers(0, n, n)], transform)
        _, _, _, _, h, m = scan(Zb, order, transform, z_keep=np.inf, edges=E, Z0=Z)
        Hc += h
        N += m
    tail = np.cumsum(Hc[::-1])[::-1]
    return np.append(tail, 0), N


def _psd_corr(R, floor=1e-6):
    R = (R + R.T) / 2
    w, V = np.linalg.eigh(R)
    R = (V * np.clip(w, floor, None)) @ V.T
    d = np.sqrt(np.diag(R))
    R = R / d[:, None] / d[None, :]
    np.fill_diagonal(R, 1.0)
    return R


def latent_corr(Z, iters=4, N=20000, seed=0):
    """Latent Gaussian correlation whose marginal-matched (tied) version reproduces the
    observed correlation of Z.  Ties attenuate correlation, so simulating with the observed
    correlation would give a null that is less correlated than the data.  Fixed-point
    iteration R_lat += R_obs - R_sim(R_lat) on one large simulated sample."""
    Z = np.asarray(Z, dtype=np.float64)
    n, p = Z.shape
    R_obs = np.corrcoef(Z.T)
    Zs = np.sort(Z, axis=0)
    cols = np.arange(p)[None, :]
    rng = np.random.default_rng(seed)
    E0 = rng.standard_normal((N, p))
    R_lat = R_obs.copy()
    for _ in range(iters):
        w, V = np.linalg.eigh(R_lat)
        G = E0 @ (V * np.sqrt(np.clip(w, 0, None))).T
        r = np.argsort(np.argsort(G, axis=0, kind='stable'), axis=0, kind='stable')
        Y = Zs[(r * n) // N, cols]
        R_sim = np.corrcoef(Y.T)
        R_lat = _psd_corr(np.clip(R_lat + (R_obs - R_sim), -0.999, 0.999))
    return R_lat


def copula_corr(Z, seed=0):
    """Latent (Gaussian-copula) correlation of the columns of Z, for simulating a null.
    Continuous data: correlation of the normal scores, consistent for any marginals (the
    Pearson r of skewed features understates it, so a null simulated with it was less
    correlated than the data).  Tied data: latent_corr, which also undoes the attenuation
    from ties."""
    Z = np.asarray(Z, dtype=np.float64)
    if (np.diff(np.sort(Z, axis=0), axis=0) < 1e-12).any():
        return latent_corr(Z, seed=seed)
    return np.corrcoef(eg.rank_int(Z).T)


def gaussian_tail(Z, order, reps, transform='int', seed=0, edges=None):
    """Pooled null of |T| under a Gaussian copula with the observed correlation matrix (identity
    for order 2, whose null is independence) and the OBSERVED marginals: each simulated column is replaced by the observed values of that
    feature placed in the simulated rank order.  This reproduces ties (zero-inflated counts),
    which a continuous Gaussian null does not: with 60% zeros the continuous version rejected
    6x too often at P = 1e-3 (remics-audit/sim/ties_check.py).  With ties, the latent
    correlation is solved so that the tied simulated data reproduce the observed correlation."""
    Z = np.ascontiguousarray(Z, dtype=np.float64)
    n, p = Z.shape
    Zs = np.sort(Z, axis=0)
    if order == 2:
        # H0 for a pair is independence (k2 = 0); simulating with the observed correlation
        # would put the tested effect itself into the null (copy pairs with T = 18 got P = 0.01)
        R = np.eye(p)
    else:
        # the nuisance for orders 3 and 4 is the LATENT (copula) correlation; with the Pearson r
        # of z-scored lognormal features transform='zscore' rejected 1.5-1.8x too often at 0.05
        R = copula_corr(Z, seed=seed + 1)
    w, V = np.linalg.eigh(R)
    S = V * np.sqrt(np.clip(w, 0, None))
    cols = np.arange(p)[None, :]
    rng = np.random.default_rng(seed)
    E = FINE if edges is None else edges
    Hc = np.zeros(len(E) - 1, np.int64)
    N = 0
    for r in range(reps):
        Gs = rng.standard_normal((n, p)) @ S.T
        G = np.empty_like(Zs)
        G[np.argsort(Gs, axis=0, kind='stable'), cols] = Zs
        G = transform_matrix(G, transform)
        _, _, _, _, h, m = scan(G, order, transform, z_keep=np.inf, edges=E)
        Hc += h
        N += m
    tail = np.cumsum(Hc[::-1])[::-1]
    return np.append(tail, 0), N


def auto_boot(m, target=2e8, lo=20, hi=2000):
    """Resamples so that the pooled null has ~target draws (resolution ~1/target)."""
    return int(np.clip(np.ceil(target / max(m, 1)), lo, hi))


def test_order(Z, order, transform='int', calibrate='gaussian', B='auto', p_store=1.0,
               seed=0, verbose=0):
    """Influence-function test of every tuple of one order.

    Returns (tuples, k, se, T, P, m, info).  P is calibrated as described in the module
    docstring ('bootstrap', 'gaussian' or 'normal').  Only tuples with P < p_store are returned
    (all of them if p_store >= 1)."""
    Z = np.ascontiguousarray(Z, dtype=np.float64)
    m = math.comb(Z.shape[1], order)
    info = {'calibrate': calibrate, 'B': 0, 'N_null': 0}
    if calibrate in ('bootstrap', 'gaussian'):
        reps = auto_boot(m) if B == 'auto' else int(B)
        tail_fn = bootstrap_tail if calibrate == 'bootstrap' else gaussian_tail
        tail, N = tail_fn(Z, order, reps, transform, seed=seed)
        info.update(B=reps, N_null=N)
        if verbose:
            print(f'  order {order}: {calibrate} null from {reps} datasets ({N} null tuples)')
        zk = 0.0
        if p_store < 1:
            zk = eg.z_for_p(p_store, tail, N)
        tup, k, T, se, _, m = scan(Z, order, transform, z_keep=zk)
        P = eg.calibrated_p(T, tail, N)
        info['tail'] = tail
    elif calibrate == 'normal':
        zk = ss.norm.isf(p_store / 2) if p_store < 1 else 0.0
        tup, k, T, se, _, m = scan(Z, order, transform, z_keep=zk)
        P = 2 * ss.norm.sf(np.abs(T))
    else:
        raise ValueError("calibrate must be 'bootstrap', 'gaussian' or 'normal'")
    bad = ~np.isfinite(T)
    if bad.any():          # degenerate groups (constant products): never significant
        T = np.where(bad, 0.0, T)
        P = np.where(bad, 1.0, P)
    keep = P < p_store if p_store < 1 else np.ones(len(P), bool)
    return tup[keep], k[keep], se[keep], T[keep], P[keep], m, info
