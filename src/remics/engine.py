"""
Numba engine for Remics redescription groups (joint cumulants of order 2-4).

Statistic (identical to remics.cumulants for standardized features):
    k2(a,b)     = E[ab]
    k3(a,b,c)   = E[abc]
    k4(a,b,c,d) = E[abcd] - E[ab]E[cd] - E[ac]E[bd] - E[ad]E[bc]

Contents:
    * permutation null (v0.1; tests full independence, not the cumulant),
    * 'model' z: Gaussian-copula null SE from Isserlis' theorem, pooled simulated null,
    * Pearson influence-function Wald z (stat='wald'; see remics.influence for the version
      that is also valid for rank-INT features and for its resampling calibration),
    * multiple-testing adjustment (BH, BY, Holm, Bonferroni).
"""
import numpy as np
import numba as nb
import pandas as pd
import scipy.stats as ss

# ----------------------------------------------------------------------------- transforms

def rank_int(X):
    """Rank-based inverse normal transform per column (Blom), ties averaged, then z-scored."""
    X = np.asarray(X, dtype=float)
    n = X.shape[0]
    R = ss.rankdata(X, axis=0, method='average')
    Z = ss.norm.ppf((R - 0.375) / (n + 0.25))
    return standardize(Z)


def standardize(Z):
    Z = Z - Z.mean(0)
    sd = Z.std(0)
    sd[sd < 1e-12] = 1.0
    return Z / sd


# ----------------------------------------------------------------------------- order 2

def _corr_z(r, n):
    """Normal-equivalent z of the exact t-test of r = 0 (bivariate-normal null)."""
    r = np.clip(r, -0.999999, 0.999999)
    t = r * np.sqrt((n - 2) / (1 - r * r))
    return np.sign(t) * ss.norm.isf(np.clip(ss.t.sf(np.abs(t), n - 2), 1e-300, 1))


def scan_order2(Z, p_keep, stat='model', edges=None):
    """All pairs. 'model': exact t-test of r = 0; 'wald': influence-function SE.
    The |z| histogram is on `edges` (ZBINS by default), like the order-3/4 scans."""
    E = ZBINS if edges is None else np.asarray(edges, dtype=np.float64)
    n, p = Z.shape
    R = Z.T @ Z / n
    if stat == 'model':
        iu = np.triu_indices(p, 1)
        k = R[iu]; z = _corr_z(k, n)
        pw = 2 * ss.norm.sf(np.abs(z))
        keep = pw < p_keep if p_keep < 1 else np.ones(len(pw), bool)
        return np.stack(iu, 1)[keep].astype(np.int32), k[keep], z[keep], np.histogram(np.abs(z), bins=E)[0], len(k)
    Z2 = Z * Z
    A = Z2.T @ Z2 / n                      # E[a^2 b^2]
    B = (Z2 * Z).T @ Z / n                 # E[a^3 b]
    m4 = (Z2 * Z2).mean(0)
    Epsi2 = A - R * (B + B.T) + R ** 2 / 4 * (m4[:, None] + m4[None, :] + 2 * A)
    se = np.sqrt(np.maximum(Epsi2, 1e-300) / (n - 1))
    iu = np.triu_indices(p, 1)
    k = R[iu]; z = k / se[iu]
    pw = 2 * ss.norm.sf(np.abs(z))
    keep = pw < p_keep if p_keep < 1 else np.ones(len(pw), bool)
    tup = np.stack(iu, 1)[keep].astype(np.int32)
    hist = np.histogram(np.abs(z), bins=E)[0]
    return tup, k[keep], z[keep], hist, len(k)


# ----------------------------------------------------------------------------- orders 3/4
# Histogram of |z| in fixed bins lets us report the full p-value distribution of
# hundreds of millions of tuples without storing them.
ZBINS = np.concatenate([np.arange(0, 6, 0.25), np.arange(6, 12, 1.0), [1e9]])
FINE = np.concatenate([np.arange(0, 12, 0.02), [1e9]])   # empirical-null calibration grid


def _hist_np(az):
    return np.histogram(az, bins=ZBINS)[0]


@nb.njit(cache=True)
def _zbin(az, edges):
    lo, hi = 0, edges.shape[0] - 1
    while hi - lo > 1:
        mid = (lo + hi) // 2
        if az >= edges[mid]:
            lo = mid
        else:
            hi = mid
    return lo


# ----------------------------------------------------------------------------- Gaussian-null variance
# Under the null 'no structure beyond pairwise' (Gaussian copula with correlation R), the
# variance of the cumulant estimator follows from R by Isserlis' theorem.  The resulting
# non-studentized z ('model' statistic) has calibrated tails; the studentized Wald z does not
# (its null tail is 2-13x too heavy at |z| = 4-5.5 for orders 3-4 on correlated metabolomics data, n ~ 280).

def _matchings(npos):
    def rec(items):
        if not items:
            yield []
            return
        a = items[0]
        for k in range(1, len(items)):
            rest = items[1:k] + items[k + 1:]
            for m in rec(rest):
                yield [(a, items[k])] + m
    return np.array(list(rec(list(range(npos)))), dtype=np.int64)


MATCH8, MATCH6, MATCH4 = _matchings(8), _matchings(6), _matchings(4)
PAIRS4 = np.array([[0, 1, 2, 3], [0, 2, 1, 3], [0, 3, 1, 2], [1, 2, 0, 3], [1, 3, 0, 2], [2, 3, 0, 1]], dtype=np.int64)


@nb.njit(cache=True)
def _gmom(v, R4, M):
    """E[prod x_{v[pos]}] for a centered Gaussian with correlation R4 (Isserlis)."""
    tot = 0.0
    for m in range(M.shape[0]):
        pr = 1.0
        for q in range(M.shape[1]):
            pr *= R4[v[M[m, q, 0]], v[M[m, q, 1]]]
        tot += pr
    return tot


@nb.njit(cache=True)
def var4_gauss(R4, M8, M6, M4, P4):
    """Var of the k4 influence function abcd - sum_s r_comp(s) x_u x_v under the Gaussian null."""
    v8 = np.array([0, 0, 1, 1, 2, 2, 3, 3])
    m4 = R4[0, 1] * R4[2, 3] + R4[0, 2] * R4[1, 3] + R4[0, 3] * R4[1, 2]
    var = _gmom(v8, R4, M8) - m4 * m4
    v6 = np.zeros(6, np.int64); v4 = np.zeros(4, np.int64)
    for a in range(4):
        v6[a] = a
    for s in range(6):
        u, w, cu, cw = P4[s, 0], P4[s, 1], P4[s, 2], P4[s, 3]
        cs = R4[cu, cw]
        v6[4] = u; v6[5] = w
        var -= 2.0 * cs * (_gmom(v6, R4, M6) - m4 * R4[u, w])
        for t in range(6):
            u2, w2, cu2, cw2 = P4[t, 0], P4[t, 1], P4[t, 2], P4[t, 3]
            v4[0] = u; v4[1] = w; v4[2] = u2; v4[3] = w2
            var += cs * R4[cu2, cw2] * (_gmom(v4, R4, M4) - R4[u, w] * R4[u2, w2])
    return var


@nb.njit(cache=True)
def _k3_stats(Z, R, i, j, k, w, stat=1):
    """(k3, z) for columns i<j<k; w = Z[:,i]*Z[:,j].  stat 1: model z (Gaussian-null SE,
    Var = (1 + r_ij^2 + r_ik^2 + r_jk^2 + 2 r_ij r_ik r_jk)/n); stat 0: studentized Wald z."""
    n = Z.shape[0]
    s = 0.0
    for t in range(n):
        s += w[t] * Z[t, k]
    k3 = s / n
    rij, rik, rjk = R[i, j], R[i, k], R[j, k]
    if stat == 1:
        v = 1.0 + rij * rij + rik * rik + rjk * rjk + 2.0 * rij * rik * rjk
        return k3, k3 * np.sqrt(n / max(v, 1e-12))
    ss_ = 0.0
    for t in range(n):
        a, b, c = Z[t, i], Z[t, j], Z[t, k]
        psi = (w[t] * c - k3 - rjk * a - rik * b - rij * c
               - 0.5 * k3 * (a * a + b * b + c * c - 3.0))
        ss_ += psi * psi
    se = np.sqrt(ss_ / (n * (n - 1.0)))
    z = k3 / se if se > 1e-300 else 0.0
    return k3, z


@nb.njit(cache=True)
def _k4_stats(Z, R, M3, i, j, k, l, u, stat=1):
    """(k4, z) for i<j<k<l; u = Z[:,i]*Z[:,j]*Z[:,k].  stat 1: model z; stat 0: Wald z
    (needs the third-moment tensor M3, local indices)."""
    n = Z.shape[0]
    s = 0.0
    for t in range(n):
        s += u[t] * Z[t, l]
    m4 = s / n
    rij, rik, ril = R[i, j], R[i, k], R[i, l]
    rjk, rjl, rkl = R[j, k], R[j, l], R[k, l]
    k4 = m4 - rij * rkl - rik * rjl - ril * rjk
    if stat == 1:
        idx = np.array([i, j, k, l])
        R4 = np.empty((4, 4))
        for a in range(4):
            for b in range(4):
                R4[a, b] = 1.0 if a == b else R[idx[a], idx[b]]
        v = var4_gauss(R4, MATCH8, MATCH6, MATCH4, PAIRS4)
        return k4, k4 * np.sqrt(n / max(v, 1e-12))
    tjkl, tikl, tijl, tijk = M3[j, k, l], M3[i, k, l], M3[i, j, l], M3[i, j, k]
    ss_ = 0.0
    for t in range(n):
        a, b, c, d = Z[t, i], Z[t, j], Z[t, k], Z[t, l]
        psi = u[t] * d - m4 - (tjkl * a + tikl * b + tijl * c + tijk * d)
        psi -= rkl * (a * b - rij) + rij * (c * d - rkl)
        psi -= rjl * (a * c - rik) + rik * (b * d - rjl)
        psi -= rjk * (a * d - ril) + ril * (b * c - rjk)
        psi -= 0.5 * k4 * (a * a + b * b + c * c + d * d - 4.0)
        ss_ += psi * psi
    se = np.sqrt(ss_ / (n * (n - 1.0)))
    z = k4 / se if se > 1e-300 else 0.0
    return k4, z


@nb.njit(parallel=True, cache=True)
def _scan3(Z, R, pairs, z_keep, edges, mode, offsets, out_t, out_k, out_z, stat):
    """mode 0: count hits per pair (returns counts, hist).  mode 1: fill outputs."""
    n, p = Z.shape
    P = pairs.shape[0]
    nb_ = edges.shape[0] - 1
    counts = np.zeros(P, np.int64)
    hist = np.zeros((P, nb_), np.int64)
    for q in nb.prange(P):
        i, j = pairs[q, 0], pairs[q, 1]
        w = Z[:, i] * Z[:, j]
        c = 0
        for k in range(j + 1, p):
            k3, z = _k3_stats(Z, R, i, j, k, w, stat)
            az = abs(z)
            if mode == 0:
                hist[q, _zbin(az, edges)] += 1
            if az >= z_keep:
                if mode == 1:
                    o = offsets[q] + c
                    out_t[o, 0] = i; out_t[o, 1] = j; out_t[o, 2] = k
                    out_k[o] = k3; out_z[o] = z
                c += 1
        counts[q] = c
    return counts, hist


@nb.njit(parallel=True, cache=True)
def _scan4(Z, R, M3, pairs, z_keep, edges, mode, offsets, out_t, out_k, out_z, stat):
    n, p = Z.shape
    P = pairs.shape[0]
    nb_ = edges.shape[0] - 1
    counts = np.zeros(P, np.int64)
    hist = np.zeros((P, nb_), np.int64)
    for q in nb.prange(P):
        i, j = pairs[q, 0], pairs[q, 1]
        w = Z[:, i] * Z[:, j]
        c = 0
        for k in range(j + 1, p):
            u = w * Z[:, k]
            for l in range(k + 1, p):
                k4, z = _k4_stats(Z, R, M3, i, j, k, l, u, stat)
                az = abs(z)
                if mode == 0:
                    hist[q, _zbin(az, edges)] += 1
                if az >= z_keep:
                    if mode == 1:
                        o = offsets[q] + c
                        out_t[o, 0] = i; out_t[o, 1] = j; out_t[o, 2] = k; out_t[o, 3] = l
                        out_k[o] = k4; out_z[o] = z
                    c += 1
        counts[q] = c
    return counts, hist


@nb.njit(parallel=True, cache=True)
def third_moments(Z):
    n, p = Z.shape
    M3 = np.zeros((p, p, p))
    for i in nb.prange(p):
        for j in range(i, p):
            for k in range(j, p):
                s = 0.0
                for t in range(n):
                    s += Z[t, i] * Z[t, j] * Z[t, k]
                s /= n
                M3[i, j, k] = s; M3[i, k, j] = s; M3[j, i, k] = s
                M3[j, k, i] = s; M3[k, i, j] = s; M3[k, j, i] = s
    return M3


def scan(Z, order, p_keep, stat='model', edges=None):
    """Scan every tuple of the given order among the columns of Z.
    stat: 'model' (Gaussian-null SE, default) or 'wald' (studentized).
    Returns (tuples [T,order] local indices, cumulant, z, |z| histogram, m tested)."""
    Z = np.ascontiguousarray(Z, dtype=np.float64)
    n, p = Z.shape
    st = 1 if stat == 'model' else 0
    E = ZBINS if edges is None else np.asarray(edges, dtype=np.float64)
    if order == 2:
        return scan_order2(Z, p_keep, stat, E)
    if p < order:
        return np.zeros((0, order), np.int32), np.zeros(0), np.zeros(0), np.zeros(len(E) - 1, np.int64), 0
    if p_keep >= 1:
        p_keep = 1.0 + 1e-9   # keep every tuple
    z_keep = ss.norm.isf(min(p_keep, 1.0) / 2) if p_keep <= 1 else -1.0
    R = Z.T @ Z / n
    pairs = np.array([(i, j) for i in range(p) for j in range(i + 1, p)], dtype=np.int64)
    dummy_t = np.zeros((1, order), np.int32); dummy_f = np.zeros(1)
    off0 = np.zeros(len(pairs), np.int64)
    if order == 3:
        counts, hist = _scan3(Z, R, pairs, z_keep, E, 0, off0, dummy_t, dummy_f, dummy_f, st)
    else:
        if st == 0 and p > 600:
            raise ValueError('order-4 Wald scan needs a panel of <= 600 features (third-moment tensor)')
        M3 = third_moments(Z) if st == 0 else np.zeros((1, 1, 1))
        counts, hist = _scan4(Z, R, M3, pairs, z_keep, E, 0, off0, dummy_t, dummy_f, dummy_f, st)
    T = int(counts.sum())
    offsets = np.concatenate([[0], np.cumsum(counts)[:-1]]).astype(np.int64)
    out_t = np.zeros((max(T, 1), order), np.int32); out_k = np.zeros(max(T, 1)); out_z = np.zeros(max(T, 1))
    if T > 0:
        if order == 3:
            _scan3(Z, R, pairs, z_keep, E, 1, offsets, out_t, out_k, out_z, st)
        else:
            _scan4(Z, R, M3, pairs, z_keep, E, 1, offsets, out_t, out_k, out_z, st)
    from math import comb
    m = comb(p, order)
    return out_t[:T], out_k[:T], out_z[:T], hist.sum(0), m


@nb.njit(parallel=True, cache=True)
def _eval(Z, R, M3, tuples, order, stat):
    T = tuples.shape[0]
    K = np.zeros(T); Zs = np.zeros(T)
    for q in nb.prange(T):
        i, j, k = tuples[q, 0], tuples[q, 1], tuples[q, 2] if order > 2 else 0
        w = Z[:, i] * Z[:, j]
        if order == 3:
            K[q], Zs[q] = _k3_stats(Z, R, i, j, k, w, stat)
        else:
            u = w * Z[:, k]
            K[q], Zs[q] = _k4_stats(Z, R, M3, i, j, k, tuples[q, 3], u, stat)
    return K, Zs


def evaluate(Z, tuples, order, stat='model'):
    """Cumulant and z ('model' or 'wald') for a given list of tuples (global column indices of Z)."""
    st = 1 if stat == 'model' else 0
    Z = np.ascontiguousarray(Z, dtype=np.float64)
    n = Z.shape[0]
    tuples = np.asarray(tuples, dtype=np.int64)
    if len(tuples) == 0:
        return np.zeros(0), np.zeros(0)
    # restrict to the columns involved to keep the third-moment tensor small
    cols, inv = np.unique(tuples.ravel(), return_inverse=True)
    loc = inv.reshape(tuples.shape).astype(np.int64)
    Zc = np.ascontiguousarray(Z[:, cols])
    R = Zc.T @ Zc / n
    if order == 2:
        a, b = Zc[:, loc[:, 0]], Zc[:, loc[:, 1]]
        r = (a * b).mean(0)
        if st == 1:
            return r, _corr_z(r, n)
        psi = a * b - r / 2 * (a * a + b * b)
        se = np.sqrt((psi ** 2).sum(0) / (n * (n - 1)))
        return r, r / se
    if order == 4 and st == 0 and len(cols) > 600:
        # evaluate in chunks of tuples so the tensor stays small
        K = np.zeros(len(loc)); Zs = np.zeros(len(loc))
        for s in range(0, len(tuples), 20000):
            K[s:s + 20000], Zs[s:s + 20000] = evaluate(Z, tuples[s:s + 20000], order, stat)
        return K, Zs
    M3 = third_moments(Zc) if (order == 4 and st == 0) else np.zeros((1, 1, 1))
    return _eval(Zc, R, M3, loc, order, st)


# ----------------------------------------------------------------------------- bootstrap

@nb.njit(cache=True)
def _cum_from_cols(Y, order):
    n = Y.shape[0]
    if order == 2:
        s = 0.0
        for t in range(n):
            s += Y[t, 0] * Y[t, 1]
        return s / n
    if order == 3:
        s = 0.0
        for t in range(n):
            s += Y[t, 0] * Y[t, 1] * Y[t, 2]
        return s / n
    s = 0.0
    r = np.zeros((4, 4))
    for t in range(n):
        s += Y[t, 0] * Y[t, 1] * Y[t, 2] * Y[t, 3]
    for a in range(4):
        for b in range(a + 1, 4):
            v = 0.0
            for t in range(n):
                v += Y[t, a] * Y[t, b]
            r[a, b] = v / n
    return s / n - r[0, 1] * r[2, 3] - r[0, 2] * r[1, 3] - r[0, 3] * r[1, 2]


@nb.njit(parallel=True, cache=True)
def _boot(Rsub, scores, B, seed, order):
    """For each tuple: B Gaussian datasets with correlation Rsub[q] (k x k), each column
    rank-INT'd to the fixed normal scores, cumulant recomputed. Returns null sd and
    the null draws' |k| for exceedance counting."""
    T = Rsub.shape[0]
    n = scores.shape[0]
    k = order
    sd = np.zeros(T); mu = np.zeros(T)
    draws = np.zeros((T, B))
    for q in nb.prange(T):
        np.random.seed(seed + q)
        Lt = np.ascontiguousarray(np.linalg.cholesky(Rsub[q]).T)
        G = np.zeros((n, k)); Y = np.zeros((n, k))
        for b in range(B):
            for t in range(n):
                for a in range(k):
                    G[t, a] = np.random.standard_normal()
            G2 = G @ Lt
            for a in range(k):
                idx = np.argsort(G2[:, a])
                for t in range(n):
                    Y[idx[t], a] = scores[t]
            draws[q, b] = _cum_from_cols(Y, order)
        mu[q] = draws[q].mean()
        sd[q] = np.sqrt(((draws[q] - mu[q]) ** 2).sum() / (B - 1))
    return mu, sd, draws


def gaussian_copula_null(Z, tuples, observed_k, order, B=1000, seed=1):
    """Parametric bootstrap under 'no beyond-pairwise structure': data ~ Gaussian copula
    with the tuple's observed correlation matrix, same n, same INT.  Returns z_boot (k/sd_null)
    and the empirical two-sided p (exceedance, add-one)."""
    tuples = np.asarray(tuples, dtype=np.int64)
    T = len(tuples)
    if T == 0:
        return np.zeros(0), np.zeros(0)
    n = Z.shape[0]
    Rsub = np.zeros((T, order, order))
    for a in range(order):
        for b in range(order):
            Rsub[:, a, b] = (Z[:, tuples[:, a]] * Z[:, tuples[:, b]]).mean(0)
    # ensure positive definiteness (shrink toward I if needed)
    for q in range(T):
        w = np.linalg.eigvalsh(Rsub[q]).min()
        if w < 1e-6:
            lam = (1e-6 - w) / (1 - w + 1e-6) + 1e-3
            Rsub[q] = (1 - lam) * Rsub[q] + lam * np.eye(order)
    scores = np.sort(standardize(ss.norm.ppf((np.arange(1, n + 1) - 0.375) / (n + 0.25))[:, None])[:, 0])
    mu, sd, draws = _boot(Rsub, scores, B, seed, order)
    zb = (observed_k - mu) / np.maximum(sd, 1e-300)
    dev = np.abs(draws - mu[:, None])
    pe = (1 + (dev >= np.abs(observed_k - mu)[:, None]).sum(1)) / (B + 1)
    return zb, pe


# ----------------------------------------------------------------------------- multiple testing

def bh(p, m=None):
    """Benjamini-Hochberg q-values for the stored p-values out of m total tests.
    Valid when every untested/unstored p-value is larger than every stored one."""
    return adjust(p, m, 'bh')


def adjust(p, m=None, method='bh'):
    """Multiple-testing adjusted p-values for the stored p-values out of m total tests.

    method: 'bh'   Benjamini-Hochberg (FDR; independence or positive regression dependence),
            'by'   Benjamini-Yekutieli (FDR under arbitrary dependence; BH x sum_{i<=m} 1/i),
            'holm' Holm step-down (FWER), 'bonferroni' (FWER).
    Truncated storage (only the p-values below p_store kept): Holm/Bonferroni values are exact;
    BH/BY values below p_store (BH) or p_store * sum 1/i (BY) are exact and larger values may be
    overstated (conservative), because the unstored tests can only lower a q-value to >= p_store."""
    p = np.asarray(p, float)
    m = len(p) if m is None else int(m)
    if len(p) == 0:
        return p.copy()
    if m < len(p):
        raise ValueError('m must be at least the number of stored p-values')
    o = np.argsort(p, kind='stable')
    ps = p[o]
    i = np.arange(1, len(p) + 1)
    if method in ('bh', 'by'):
        c = 1.0 if method == 'bh' else (np.log(m) + 0.5772156649015329 + 1 / (2 * m)
                                       if m > 1e6 else np.sum(1.0 / np.arange(1, m + 1)))
        q = ps * m * c / i
        q = np.minimum.accumulate(q[::-1])[::-1]
    elif method == 'holm':
        q = np.maximum.accumulate(ps * (m - i + 1))
    elif method == 'bonferroni':
        q = ps * m
    else:
        raise ValueError("method must be 'bh', 'by', 'holm' or 'bonferroni'")
    out = np.empty_like(q)
    out[o] = np.minimum(q, 1.0)
    return out


def p_from_z(z):
    return 2 * ss.norm.sf(np.abs(z))


# ----------------------------------------------------------------------------- permutation null
# Remics' original null: every column permuted independently, cumulant recomputed.
# Computed here for all tuples at once on each permuted matrix (same per-tuple null).

def _pair_offsets(p, order):
    pairs = np.array([(i, j) for i in range(p) for j in range(i + 1, p)], dtype=np.int64)
    if order == 3:
        cnt = p - 1 - pairs[:, 1]
    else:
        r = p - 1 - pairs[:, 1]
        cnt = r * (r - 1) // 2
    off = np.concatenate([[0], np.cumsum(cnt)[:-1]]).astype(np.int64)
    return pairs, off


@nb.njit(parallel=True, cache=True)
def _all_k(Z, R, pairs, off, order, out):
    n, p = Z.shape
    for q in nb.prange(pairs.shape[0]):
        i, j = pairs[q, 0], pairs[q, 1]
        w = Z[:, i] * Z[:, j]
        o = off[q]
        for k in range(j + 1, p):
            if order == 3:
                s = 0.0
                for t in range(n):
                    s += w[t] * Z[t, k]
                out[o] = s / n
                o += 1
            else:
                u = w * Z[:, k]
                for l in range(k + 1, p):
                    s = 0.0
                    for t in range(n):
                        s += u[t] * Z[t, l]
                    out[o] = s / n - R[i, j] * R[k, l] - R[i, k] * R[j, l] - R[i, l] * R[j, k]
                    o += 1


def all_cumulants(Z, order):
    """Cumulant of every tuple of the given order, lexicographic order of itertools.combinations."""
    Z = np.ascontiguousarray(Z, dtype=np.float64)
    n, p = Z.shape
    R = Z.T @ Z / n
    if order == 2:
        return R[np.triu_indices(p, 1)]
    from math import comb
    pairs, off = _pair_offsets(p, order)
    out = np.zeros(comb(p, order))
    _all_k(Z, R, pairs, off, order, out)
    return out


def permutation_null(Z, order, n_iter=50, seed=0, max_tuples=3e8):
    """Mean and sd of each tuple's cumulant under independent column permutation."""
    from math import comb
    p = Z.shape[1]
    m = comb(p, order)
    if m > max_tuples:
        raise MemoryError(f'{m} tuples: permutation null needs O(m) memory; use null="gaussian" or a smaller panel')
    rng = np.random.default_rng(seed)
    s1 = np.zeros(m); s2 = np.zeros(m)
    for b in range(n_iter):
        Zp = np.ascontiguousarray(np.take_along_axis(Z, rng.random(Z.shape).argsort(0), 0))
        k = all_cumulants(Zp, order)
        s1 += k; s2 += k * k
    mn = s1 / n_iter
    sd = np.sqrt(np.maximum(s2 / n_iter - mn ** 2, 0))
    return mn, sd


def lex_tuples(p, order, idx):
    """Decode lexicographic combination indices (np.int64 array) into tuples."""
    from math import comb
    idx = np.asarray(idx, dtype=np.int64)
    out = np.zeros((len(idx), order), np.int64)
    for r, x in enumerate(idx):
        x = int(x); start = 0
        for pos in range(order):
            left = order - pos - 1
            c = start
            while True:
                cnt = comb(p - c - 1, left)
                if x < cnt:
                    break
                x -= cnt; c += 1
            out[r, pos] = c; start = c + 1
    return out


# ----------------------------------------------------------------------------- empirical null
# The order-4 model z has heavy null tails at n ~ 300 (|z| >= 5: ~9x the normal rate), because
# the estimator is a mean of products of four variables; the order-3 model z is conservative
# for strongly correlated triples after rank-INT (P<.05: 0.018 at mean |r| 0.4).  Its null distribution is calibrated
# by simulating Gaussian-copula datasets with the observed correlation matrix and pooling the
# |z| of every group in the same family.

def null_tail(Z, order, reps, panels=None, seed=0, transform='int'):
    """Pooled null tail of the model |z|: returns (tail, N) with tail[i] = #{|z0| >= FINE[i]}.
    Simulated datasets get the same transform as the data ('int': rank-INT, 'zscore':
    standardize).  Rank-INT'ing the null of z-scored data bounds its tails and made the test
    anti-conservative (FPR 0.08 at alpha = 0.05 for correlated Gaussian quartets, n = 300).

    With transform='zscore' this null has Gaussian marginals, i.e. it tests joint normality:
    for skewed features it rejects almost everything (FPR 0.5 at 0.05, lognormal, n = 150).
    Keeping the observed marginals instead fixes that but makes the non-studentized model z
    anti-conservative for Gaussian data (order 3: 0.068), so it is not done here; use
    null='influence' (studentized; calibrated for skewed z-scored data) or transform='int'."""
    if transform not in ('int', 'zscore'):
        raise ValueError("transform must be 'zscore' or 'int'")
    tf = rank_int if transform == 'int' else standardize
    Z = np.ascontiguousarray(Z, dtype=np.float64)
    n, p = Z.shape
    panels = [np.arange(p)] if panels is None else [np.asarray(pc) for pc in panels if len(pc) >= order]
    used = np.unique(np.concatenate(panels)) if panels else np.arange(0)
    loc = {c: i for i, c in enumerate(used)}
    panels = [np.array([loc[c] for c in pc]) for pc in panels]
    Z = np.ascontiguousarray(Z[:, used]); p = Z.shape[1]
    w, V = np.linalg.eigh(np.corrcoef(Z.T))
    S = V * np.sqrt(np.clip(w, 0, None))
    rng = np.random.default_rng(seed)
    H = np.zeros(len(FINE) - 1, np.int64); N = 0
    for r in range(reps):
        G = tf(rng.standard_normal((n, p)) @ S.T)
        for pc in panels:
            if len(pc) < order:
                continue
            _, _, _, h, m = scan(np.ascontiguousarray(G[:, pc]), order, 1e-300, stat='model', edges=FINE)
            H += h; N += m
    tail = np.cumsum(H[::-1])[::-1]
    return np.append(tail, 0), N


def calibrated_p(z, tail, N):
    """Empirical two-sided p of |z| against the pooled null (lower grid edge: conservative)."""
    z = np.asarray(z, dtype=float)
    i = np.clip(np.searchsorted(FINE, np.abs(z), side='right') - 1, 0, len(FINE) - 1)
    return np.where(np.isfinite(z), (1.0 + tail[i]) / (N + 1.0), 1.0)   # NaN z: P = 1, not the floor


def z_for_p(p, tail, N):
    """Smallest grid |z| with calibrated p <= p (scan threshold that keeps every candidate)."""
    pc = (1.0 + tail) / (N + 1.0)
    ok = np.flatnonzero(pc <= p)
    return FINE[ok[0]] if len(ok) else np.inf


def auto_reps(m, target=2e8, lo=1, hi=1000):
    return int(np.clip(np.ceil(target / max(m, 1)), lo, hi))
