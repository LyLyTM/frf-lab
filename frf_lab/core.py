"""Exact finite analogue of OOB prediction regions for functional RFs.

Paper: Serrano & Garcia-Portugues, "Prediction regions for
functional-valued random forests" (arXiv:2612.28190, submitted
17/12/2026).  The region (their eq. 4) is the open ball centred at the
forest prediction m_hat(x) with radius the (1-alpha) empirical quantile
of the out-of-bag errors R_i^oob = d(Y_i, Y_hat_(i)) (their eq. 3).

Analogue: quantile curves on a 3-point grid u in {1/4, 1/2, 3/4},
curve(t) = loc + scale * z(t), z = (-1, 0, 1), so the squared
Wasserstein/L2 distance is  d2 = dloc^2 + (2/3) dscale^2  exactly.
Predictor X in {0, 1}; following the paper's Section 4 DGP
Y = C - log(1+X) + (S + X^2) Phi^{-1}, we set loc = C - X/2,
scale = S + X, with discrete rational (C, S), E[C] = 1/4, E[S] = 1/2,
so m(x) = (1/4 - x/2, 1/2 + x) and the radial error d(Y, m(X)) is
independent of X (assumption c.2.2) in the base scenario.

Trees are stumps splitting on X (leaf = Frechet mean = pointwise mean
of the bootstrap sample in the leaf; empty leaf falls back to the
global bootstrap mean -- the paper does not specify this case, nor
what happens when an observation has no OOB tree).  The B -> infinity
forest is computed in closed form: by symmetry of the bootstrap
counts inside a leaf,

    m_hat_inf(x) = (1-p0) * leaf_mean + p0 * outside_mean,
    p0 = P(bootstrap leaf empty) = ((n-l)/n)^n,  l = leaf size,

and similarly for the OOB prediction conditioning on K_i = 0.
Tests verify both identities against brute-force enumeration of all
bootstrap count vectors.  Coverage Types I-IV (paper Section 3) are
then exact Fractions by enumerating training-sample count vectors.
Finite B is exact for B=1 and Monte Carlo at the paper's scale
(n=400, B=200, continuous C/S, binned-X forest).
"""

import math
import random
from collections import Counter
from fractions import Fraction as F
from functools import lru_cache
from math import comb, factorial

KAPPA = F(2, 3)  # mean of z^2 for z = (-1, 0, 1)


# ---------------------------------------------------------------- types
def types(scenario="base"):
    """List of (x, loc, scale, prob) with Fraction entries."""
    out = []
    if scenario == "rich":
        cs = [(F(0), F(1, 4)), (F(1, 6), F(1, 4)),
              (F(1, 3), F(1, 4)), (F(1, 2), F(1, 4))]
        ss = [(F(0), F(1, 4)), (F(1, 3), F(1, 4)),
              (F(2, 3), F(1, 4)), (F(1), F(1, 4))]
        for x in (0, 1):
            for c, pc in cs:
                for s, ps in ss:
                    out.append((x, c - F(x, 2), s + x, F(1, 2) * pc * ps))
        return out
    for x in (0, 1):
        if scenario == "base":
            cs = [(F(0), F(2, 3)), (F(3, 4), F(1, 3))]
            ss = [(F(0), F(2, 3)), (F(3, 2), F(1, 3))]
            pairs = [(c, s, pc * ps) for c, pc in cs for s, ps in ss]
        elif scenario == "hetero":  # radial error depends on X: c.2.2 fails
            cs = [(F(0), F(2, 3)), (F(3, 4), F(1, 3))]
            if x == 0:
                ss = [(F(0), F(2, 3)), (F(3, 2), F(1, 3))]
            else:  # scale noise +-1 instead of -1/2/+1
                ss = [(F(-1, 2), F(1, 2)), (F(3, 2), F(1, 2))]
            pairs = [(c, s, pc * ps) for c, pc in cs for s, ps in ss]
        elif scenario == "loc_only":
            pairs = [(F(0), F(1, 2), F(2, 3)), (F(3, 4), F(1, 2), F(1, 3))]
        elif scenario == "scale_only":
            pairs = [(F(1, 4), F(0), F(2, 3)), (F(1, 4), F(3, 2), F(1, 3))]
        elif scenario == "corr":  # C, S perfectly correlated, same marginals
            pairs = [(F(0), F(0), F(2, 3)), (F(3, 4), F(3, 2), F(1, 3))]
        elif scenario == "symmetric":  # radial error is a constant
            pairs = [(c, s, F(1, 4)) for c in (F(0), F(1, 2))
                     for s in (F(0), F(1))]
        else:
            raise ValueError(scenario)
        for c, s, p in pairs:
            out.append((x, c - F(x, 2), s + x, F(1, 2) * p))
    return out


def m_true(x):
    return (F(1, 4) - F(x, 2), F(1, 2) + x)


def d2(a, b):
    return (a[0] - b[0]) ** 2 + KAPPA * (a[1] - b[1]) ** 2


def radial_dist(scenario="base", x=None):
    """Exact distribution of d2(Y, m(X)), optionally given X=x."""
    dist = Counter()
    for t in types(scenario):
        if x is not None and t[0] != x:
            continue
        p = t[3] * (2 if x is not None else 1)
        dist[d2((t[1], t[2]), m_true(t[0]))] += p
    return dict(sorted(dist.items()))


def oracle_coverage(alpha, scenario="base", strict=True, x=None):
    """Coverage of ball centred at true m(x), radius = population
    (1-alpha) quantile of the radial error (smallest r with
    P(d2 <= r) >= 1-alpha).  Strictness is the paper's '<' in eq. (4)."""
    dist = radial_dist(scenario, x)
    cum = F(0)
    radius2 = None
    for r2, p in dist.items():
        cum += p
        if cum >= 1 - alpha:
            radius2 = r2
            break
    cov = sum(p for r2, p in dist.items()
              if (r2 < radius2 if strict else r2 <= radius2))
    return radius2, cov


# ------------------------------------------------------------- combinatorics
def compositions(n, k):
    """Count vectors of n into k nonnegative parts."""
    if k == 1:
        yield (n,)
        return
    for v in range(n + 1):
        for rest in compositions(n - v, k - 1):
            yield (v,) + rest


def multinomial_weight(counts, probs):
    n = sum(counts)
    w = F(factorial(n))
    for c, p in zip(counts, probs):
        w = w * p ** c / factorial(c)
    return w


# ------------------------------------------------------------------ forest
def _mean(sample, idxs):
    return (sum(sample[i][1] for i in idxs) / len(idxs),
            sum(sample[i][2] for i in idxs) / len(idxs))


def tree_pred(sample, boot_counts, x, split=True):
    """One stump tree trained on a bootstrap resample (counts per
    training position).  Empty leaf -> global bootstrap mean."""
    n = len(sample)
    leaf = [i for i in range(n) if not split or sample[i][0] == x]
    tot = sum(boot_counts[i] for i in leaf)
    if tot == 0:
        leaf, tot = list(range(n)), n
    return (sum(boot_counts[i] * sample[i][1] for i in leaf) / tot,
            sum(boot_counts[i] * sample[i][2] for i in leaf) / tot)


def mhat_inf(sample, x, split=True):
    """B -> infinity forest prediction, closed form (see module doc)."""
    n = len(sample)
    leaf = [i for i in range(n) if not split or sample[i][0] == x]
    out = [i for i in range(n) if i not in leaf]
    if not leaf:
        return _mean(sample, list(range(n)))
    if not out:
        return _mean(sample, leaf)
    p0 = F(n - len(leaf), n) ** n
    lm, om = _mean(sample, leaf), _mean(sample, out)
    return ((1 - p0) * lm[0] + p0 * om[0],
            (1 - p0) * lm[1] + p0 * om[1])


def oob_inf(sample, i, split=True):
    """B -> infinity OOB prediction for position i: E[tree pred at
    X_i | K_i = 0] over bootstrap counts."""
    n = len(sample)
    x = sample[i][0]
    leaf = [j for j in range(n)
            if j != i and (not split or sample[j][0] == x)]
    out = [j for j in range(n) if j != i and j not in leaf]
    if not leaf:
        return _mean(sample, [j for j in range(n) if j != i])
    if not out:
        return _mean(sample, leaf)
    p0 = F(n - 1 - len(leaf), n - 1) ** n
    lm, om = _mean(sample, leaf), _mean(sample, out)
    return ((1 - p0) * lm[0] + p0 * om[0],
            (1 - p0) * lm[1] + p0 * om[1])


def loo_pred(sample, i):
    n = len(sample)
    leaf = [j for j in range(n) if j != i and sample[j][0] == sample[i][0]]
    if not leaf:
        leaf = [j for j in range(n) if j != i]
    return _mean(sample, leaf)


def prob_oob(n):
    """P(a given observation is OOB for a given tree)."""
    return F(n - 1, n) ** n


def prob_no_oob_tree(n, B):
    return (1 - prob_oob(n)) ** B


def leaf_empty_prob(n, leaf_size):
    return F(n - leaf_size, n) ** n


def tree_pred_var(sample, x, split=True):
    """Exact Var over bootstrap counts of one tree's prediction
    (summed over loc and kappa-weighted scale).  Finite-B forest
    variance is this divided by B."""
    n = len(sample)
    mu = mhat_inf(sample, x, split)
    var = F(0)
    for counts in compositions(n, n):
        w = multinomial_weight(counts, [F(1, n)] * n)
        var += w * d2(tree_pred(sample, counts, x, split), mu)
    return var


# ------------------------------------------------------------------ radius
def radius_index(n, alpha, conv="higher"):
    """Order-statistic index k (1-based) for the (1-alpha) empirical
    quantile of n errors, under three conventions."""
    if conv == "higher":
        k = math.ceil((1 - alpha) * n)
    elif conv == "lower":
        k = math.floor((1 - alpha) * n)
    elif conv == "conformal":  # split-conformal correction
        k = math.ceil((n + 1) * (1 - alpha))
    else:
        raise ValueError(conv)
    return max(1, min(n, k))


def quantile_conventions(errors2, alpha):
    """Float radii under common empirical-quantile definitions."""
    r = sorted(math.sqrt(float(e)) for e in errors2)
    n = len(r)
    q = float(1 - alpha)
    h = (n - 1) * q
    lo, hi = math.floor(h), math.ceil(h)
    return {
        "higher": r[radius_index(n, alpha, "higher") - 1],
        "lower": r[radius_index(n, alpha, "lower") - 1],
        "linear": r[lo] + (h - lo) * (r[hi] - r[lo]),
        "midpoint": (r[lo] + r[hi]) / 2,
        "conformal": r[radius_index(n, alpha, "conformal") - 1],
    }


# ------------------------------------------------------- exact coverage
@lru_cache(maxsize=None)
def exact_coverage(n, alpha, scenario="base", split=True, strict=True,
                   conv="higher", err="oob"):
    """Exact Type I/III coverage of the infinite forest, plus the
    Type II distribution (conditional coverage given training set)
    and expected squared radius.  All Fractions.  Computed from
    type-count vectors: leaf means and per-type OOB predictions are
    aggregates of the counts, never expanded per position."""
    ty = types(scenario)
    probs = [t[3] for t in ty]
    den = 1
    for p in probs:
        den = den * p.denominator // math.gcd(den, p.denominator)
    a_int = [int(p * den) for p in probs]     # prob = a_int / den
    den_n = den ** n
    k = radius_index(n, alpha, conv)
    tot_num, tot_x_num = 0, {0: 0, 1: 0}
    cond = []          # (weight, conditional coverage)  -> Type II
    cond_x = {0: [], 1: []}                            # -> Type IV
    exp_r2, p_r2_zero = F(0), F(0)
    for counts in compositions(n, len(ty)):
        # integer weight: P(counts) = w_int / den_n
        w_int, rem = 1, n
        for c, a in zip(counts, a_int):
            if c:
                w_int *= comb(rem, c) * a ** c
                rem -= c
        # aggregates per leaf (x=0, x=1) and overall
        agg = {0: [0, F(0), F(0)], 1: [0, F(0), F(0)]}
        for c, t in zip(counts, ty):
            if c:
                a = agg[t[0]]
                a[0] += c
                a[1] += c * t[1]
                a[2] += c * t[2]
        tot_agg = [agg[0][0] + agg[1][0], agg[0][1] + agg[1][1],
                   agg[0][2] + agg[1][2]]

        def mean_of(a):
            return (a[1] / a[0], a[2] / a[0])

        mh = {}
        for x in (0, 1):
            if not split:
                mh[x] = mean_of(tot_agg)
            elif agg[x][0] == 0:
                mh[x] = mean_of(tot_agg)
            elif agg[1 - x][0] == 0:
                mh[x] = mean_of(agg[x])
            else:
                p0 = F(agg[1 - x][0], n) ** n
                lm, om = mean_of(agg[x]), mean_of(agg[1 - x])
                mh[x] = ((1 - p0) * lm[0] + p0 * om[0],
                         (1 - p0) * lm[1] + p0 * om[1])
        errs = []
        for c, t in zip(counts, ty):
            if not c:
                continue
            if err == "inbag":
                e = d2((t[1], t[2]), mh[t[0]])
            elif err == "loo":
                leaf = [agg[t[0]][0] - 1, agg[t[0]][1] - t[1],
                        agg[t[0]][2] - t[2]]
                if leaf[0] == 0:
                    leaf = [n - 1, tot_agg[1] - t[1], tot_agg[2] - t[2]]
                e = d2((t[1], t[2]), mean_of(leaf))
            elif err == "oob":
                if not split:
                    leaf = [n - 1, tot_agg[1] - t[1], tot_agg[2] - t[2]]
                    pred = mean_of(leaf)
                else:
                    leaf = [agg[t[0]][0] - 1, agg[t[0]][1] - t[1],
                            agg[t[0]][2] - t[2]]
                    out = agg[1 - t[0]]
                    if leaf[0] == 0:
                        pred = mean_of(out) if out[0] else mean_of(
                            [n - 1, tot_agg[1] - t[1], tot_agg[2] - t[2]])
                    elif out[0] == 0:
                        pred = mean_of(leaf)
                    else:
                        p0 = F(out[0], n - 1) ** n
                        lm, om = mean_of(leaf), mean_of(out)
                        pred = ((1 - p0) * lm[0] + p0 * om[0],
                                (1 - p0) * lm[1] + p0 * om[1])
                e = d2((t[1], t[2]), pred)
            else:
                raise ValueError(err)
            errs += [e] * c
        errs.sort()
        r2 = errs[k - 1]
        exp_r2 += w_int * r2
        if r2 == 0:
            p_r2_zero += w_int
        cov_num, cov_x_num = 0, {0: 0, 1: 0}
        for t, a in zip(ty, a_int):
            dd = d2((t[1], t[2]), mh[t[0]])
            if dd < r2 if strict else dd <= r2:
                cov_num += a
                cov_x_num[t[0]] += 2 * a
        tot_num += w_int * cov_num
        w = F(w_int, den_n)
        cond.append((w, F(cov_num, den)))
        for x in (0, 1):
            tot_x_num[x] += w_int * cov_x_num[x]
            cond_x[x].append((w, F(cov_x_num[x], den)))
    return {"cov": F(tot_num, den_n * den),
            "cov_x": {x: F(tot_x_num[x], den_n * den) for x in (0, 1)},
            "cond": cond, "cond_x": cond_x,
            "exp_r2": exp_r2 / den_n,
            "p_r2_zero": F(p_r2_zero, den_n)}


def cond_summary(cond):
    """Mean / sd / quantiles / P(cond cov < nominal - 0.1) helpers
    over a (weight, value) distribution.  Floats."""
    mean = float(sum(w * v for w, v in cond))
    var = float(sum(w * v * v for w, v in cond)) - mean ** 2
    srt = sorted(cond, key=lambda z: z[1])

    def quant(q):
        cum = F(0)
        for w, v in srt:
            cum += w
            if cum >= q:
                return float(v)
        return float(srt[-1][1])

    return {"mean": mean, "sd": math.sqrt(max(var, 0.0)),
            "q05": quant(F(1, 20)), "q50": quant(F(1, 2)),
            "q95": quant(F(19, 20)),
            "min": float(srt[0][1]), "max": float(srt[-1][1])}


def exact_coverage_b1(n, alpha, scenario="base", strict=True):
    """Exact coverage with a single tree (B=1).  OOB errors exist
    only for positions left out of the bootstrap; if none are left
    out the radius is undefined (counted separately, region taken
    as empty).  Returns (coverage, P(radius undefined),
    E[#OOB errors])."""
    ty = types(scenario)
    probs = [t[3] for t in ty]
    tot, p_undef, exp_m = F(0), F(0), F(0)
    for counts in compositions(n, len(ty)):
        w_s = multinomial_weight(counts, probs)
        sample = []
        for c, t in zip(counts, ty):
            sample += [t] * c
        for boot in compositions(n, n):
            w = w_s * multinomial_weight(boot, [F(1, n)] * n)
            mh = {x: tree_pred(sample, boot, x) for x in (0, 1)}
            errs = sorted(d2((t[1], t[2]), mh[t[0]])
                          for i, t in enumerate(sample) if boot[i] == 0)
            exp_m += w * len(errs)
            if not errs:
                p_undef += w
                continue
            r2 = errs[radius_index(len(errs), alpha, "higher") - 1]
            cov = F(0)
            for t in ty:
                dd = d2((t[1], t[2]), mh[t[0]])
                if dd < r2 if strict else dd <= r2:
                    cov += t[3]
            tot += w * cov
    return tot, p_undef, exp_m


def split_conformal_oracle(m, alpha, scenario="base", strict=False):
    """Exact coverage when the centre is the true m(x) and the radius
    is the conformal order statistic of m independent calibration
    radial errors.  Benchmark for what calibration alone delivers."""
    dist = radial_dist(scenario)
    vals = sorted(dist)
    tot = F(0)
    k = min(m, math.ceil((m + 1) * (1 - alpha)))
    # distribution of k-th order statistic of m draws from dist
    for counts in compositions(m, len(vals)):
        w = multinomial_weight(counts, [dist[v] for v in vals])
        cum, r2 = 0, vals[-1]
        for c, v in zip(counts, vals):
            cum += c
            if cum >= k:
                r2 = v
                break
        cov = sum(p for v, p in dist.items()
                  if (v < r2 if strict else v <= r2))
        tot += w * cov
    return tot


# ------------------------------------------------- Frechet mean / geometry
def frechet_median_interval(values):
    """L1 Frechet mean (median) of scalars: any point of the returned
    interval minimises E|Y - y|; non-unique for even counts."""
    s = sorted(values)
    n = len(s)
    if n % 2:
        return (s[n // 2], s[n // 2])
    return (s[n // 2 - 1], s[n // 2])


def ball_monotone_fraction(centre_scale, radius):
    """Fraction (area) of the prediction ball {dl^2 + kappa db^2 <
    R^2} whose curves are still monotone quantile curves
    (centre_scale + db >= 0).  Float, closed form."""
    a = float(centre_scale)
    R = float(radius)
    bmax = R / math.sqrt(float(KAPPA))  # max |db|
    if a >= bmax:
        return 1.0
    if a <= -bmax:
        return 0.0
    t = -a / bmax  # db/bmax threshold
    # area fraction of unit disc with y >= t
    return (math.acos(t) - t * math.sqrt(1 - t * t)) / math.pi


# ------------------------------------------- Monte Carlo at paper scale
def mc_paper_scale(reps=60, n=400, B=200, bins=8, alphas=(0.01, 0.05, 0.10),
                   seed=20261221, hetero=False, tests=25):
    """Continuous analogue of the paper's Section 4: X~U(0,1),
    C~Gamma(1/2, scale 1/2) (mean 1/4), S~Exp(rate 2) (mean 1/2),
    curve loc = C - log(1+X), scale = S + X^2, d2 = dloc^2 + dscale^2
    (integral of Phi^{-1} is 0, of its square is 1).  Forest: fixed
    partition of X into `bins` bins, bootstrap leaf means, B trees.
    Returns Type I coverage and Type III at x=0, 1/2, 1 per alpha,
    plus mean radius.  Seeded Monte Carlo, floats."""
    rng = random.Random(seed)
    hits = {a: 0 for a in alphas}
    hits_x = {a: [0, 0, 0] for a in alphas}
    radii = {a: 0.0 for a in alphas}
    xs_test = [0.0, 0.5, 1.0]

    def draw(x):
        c = rng.gammavariate(0.5, 0.5)
        s = rng.expovariate(2.0) * (2.0 if (hetero and x > 0.5) else 1.0)
        return (c - math.log1p(x), s + x * x)

    for _ in range(reps):
        X = [rng.random() for _ in range(n)]
        Y = [draw(x) for x in X]
        bn = [min(bins - 1, int(x * bins)) for x in X]
        # per tree: bin sums/counts; accumulate full and OOB predictions
        full = [[0.0, 0.0] for _ in range(bins)]
        oob_sum = [[0.0, 0.0] for _ in range(n)]
        oob_cnt = [0] * n
        for _b in range(B):
            cnt = [0] * bins
            sl = [0.0] * bins
            ss = [0.0] * bins
            inbag = [False] * n
            gl = gs = 0.0
            for _i in range(n):
                j = rng.randrange(n)
                inbag[j] = True
                b = bn[j]
                cnt[b] += 1
                sl[b] += Y[j][0]
                ss[b] += Y[j][1]
                gl += Y[j][0]
                gs += Y[j][1]
            leaf = [(sl[b] / cnt[b], ss[b] / cnt[b]) if cnt[b]
                    else (gl / n, gs / n) for b in range(bins)]
            for b in range(bins):
                full[b][0] += leaf[b][0] / B
                full[b][1] += leaf[b][1] / B
            for i in range(n):
                if not inbag[i]:
                    oob_cnt[i] += 1
                    oob_sum[i][0] += leaf[bn[i]][0]
                    oob_sum[i][1] += leaf[bn[i]][1]
        errs = sorted(math.hypot(Y[i][0] - oob_sum[i][0] / oob_cnt[i],
                                 Y[i][1] - oob_sum[i][1] / oob_cnt[i])
                      for i in range(n) if oob_cnt[i])
        m = len(errs)
        for a in alphas:
            r = errs[min(m, math.ceil((1 - a) * m)) - 1]
            radii[a] += r / reps
            for _t in range(tests):
                xt = rng.random()
                yt = draw(xt)
                c = full[min(bins - 1, int(xt * bins))]
                if math.hypot(yt[0] - c[0], yt[1] - c[1]) < r:
                    hits[a] += 1
                for xi, xv in enumerate(xs_test):
                    yv = draw(xv)
                    c = full[min(bins - 1, int(xv * bins))]
                    if math.hypot(yv[0] - c[0], yv[1] - c[1]) < r:
                        hits_x[a][xi] += 1
    return {a: {"type1": hits[a] / (reps * tests),
                "type3": [h / (reps * tests) for h in hits_x[a]],
                "radius": radii[a]} for a in alphas}
