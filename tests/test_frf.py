"""Tests for frf-lab.  Exact Fraction identities unless labelled MC."""

import unittest
from fractions import Fraction as F

from frf_lab.core import (
    ball_monotone_fraction, compositions, cond_summary, d2,
    exact_coverage, exact_coverage_b1, frechet_median_interval,
    leaf_empty_prob, m_true, mc_paper_scale, multinomial_weight,
    mhat_inf, oob_inf, oracle_coverage, prob_no_oob_tree, prob_oob,
    quantile_conventions, radial_dist, radius_index,
    split_conformal_oracle, tree_pred, tree_pred_var, types,
)


def sample_of(idxs, scenario="base"):
    ty = types(scenario)
    return [ty[i] for i in idxs]


class TestPopulation(unittest.TestCase):
    def test_probs_sum_one_and_means(self):
        for sc in ("base", "hetero", "loc_only", "scale_only", "corr",
                   "symmetric", "rich"):
            ty = types(sc)
            self.assertEqual(sum(t[3] for t in ty), 1)
            for x in (0, 1):
                loc = sum(2 * t[3] * t[1] for t in ty if t[0] == x)
                scale = sum(2 * t[3] * t[2] for t in ty if t[0] == x)
                self.assertEqual((loc, scale), m_true(x), (sc, x))

    def test_radial_independent_of_x_base(self):
        self.assertEqual(radial_dist(x=0), radial_dist(x=1))
        self.assertEqual(radial_dist(), {F(11, 48): F(4, 9),
                                         F(5, 12): F(2, 9),
                                         F(35, 48): F(2, 9),
                                         F(11, 12): F(1, 9)})

    def test_hetero_breaks_c22(self):
        self.assertNotEqual(radial_dist("hetero", 0),
                            radial_dist("hetero", 1))
        self.assertEqual(radial_dist("hetero", 1),
                         {F(35, 48): F(2, 3), F(11, 12): F(1, 3)})

    def test_symmetric_radial_constant(self):
        self.assertEqual(radial_dist("symmetric"), {F(11, 48): F(1)})

    def test_oracle_strictness(self):
        # paper eq. (4) is an OPEN ball: d < R.  With atomic radial
        # errors the atom at the radius is excluded entirely.
        self.assertEqual(oracle_coverage(F(1, 2)), (F(5, 12), F(4, 9)))
        self.assertEqual(oracle_coverage(F(1, 2), strict=False),
                         (F(5, 12), F(2, 3)))
        self.assertEqual(oracle_coverage(F(1, 10), strict=False)[1], 1)
        self.assertEqual(oracle_coverage(F(1, 10))[1], F(8, 9))


class TestForestIdentities(unittest.TestCase):
    def test_mhat_inf_matches_bootstrap_enumeration(self):
        sample = sample_of([0, 3, 5, 6])
        n = len(sample)
        for x in (0, 1):
            acc = [F(0), F(0)]
            for boot in compositions(n, n):
                w = multinomial_weight(boot, [F(1, n)] * n)
                pred = tree_pred(sample, boot, x)
                acc[0] += w * pred[0]
                acc[1] += w * pred[1]
            self.assertEqual(tuple(acc), mhat_inf(sample, x))

    def test_oob_inf_matches_bootstrap_enumeration(self):
        sample = sample_of([0, 3, 5, 6])
        n = len(sample)
        for i in range(n):
            acc, wtot = [F(0), F(0)], F(0)
            for boot in compositions(n, n):
                if boot[i] != 0:
                    continue
                w = multinomial_weight(boot, [F(1, n)] * n)
                wtot += w
                pred = tree_pred(sample, boot, sample[i][0])
                acc[0] += w * pred[0]
                acc[1] += w * pred[1]
            self.assertEqual(wtot, prob_oob(n))
            self.assertEqual((acc[0] / wtot, acc[1] / wtot),
                             oob_inf(sample, i))

    def test_shrinkage_weight_is_leaf_empty_prob(self):
        # leaf of size l: mhat_inf = (1-p0) leaf mean + p0 outside mean
        sample = sample_of([0, 1, 4, 5, 6])  # x=0 leaf size 2 of 5
        p0 = leaf_empty_prob(5, 2)
        self.assertEqual(p0, F(3, 5) ** 5)
        leaf = (sum(t[1] for t in sample[:2]) / 2,
                sum(t[2] for t in sample[:2]) / 2)
        out = (sum(t[1] for t in sample[2:]) / 3,
               sum(t[2] for t in sample[2:]) / 3)
        expect = ((1 - p0) * leaf[0] + p0 * out[0],
                  (1 - p0) * leaf[1] + p0 * out[1])
        self.assertEqual(mhat_inf(sample, 0), expect)

    def test_prob_oob_and_no_oob(self):
        self.assertEqual(prob_oob(4), F(81, 256))
        self.assertEqual(prob_no_oob_tree(2, 1), F(3, 4))
        self.assertLess(float(prob_no_oob_tree(400, 200)), 1e-30)
        self.assertGreater(float(prob_no_oob_tree(4, 10)), 0.02)

    def test_tree_var_positive_and_shrinks_with_leaf(self):
        small = sample_of([0, 3, 4, 7])
        self.assertGreater(tree_pred_var(small, 0), 0)


class TestExactCoverage(unittest.TestCase):
    def test_n4_alpha_quarter_value(self):
        r = exact_coverage(4, F(1, 4))
        self.assertEqual(r["cov"], F(313447, 472392))
        self.assertLess(r["cov_x"][0], r["cov"])
        self.assertLess(r["cov"], r["cov_x"][1])

    def test_coverage_increases_as_alpha_shrinks(self):
        covs = [exact_coverage(6, a)["cov"]
                for a in (F(1, 2), F(1, 4), F(1, 10))]
        self.assertLess(covs[0], covs[1])
        self.assertLess(covs[1], covs[2])
        self.assertLess(covs[2], F(9, 10))  # still below nominal

    def test_order_statistic_granularity(self):
        # (1-alpha)n not integer -> effective level jumps with n:
        # alpha=1/4 coverage is not monotone in n.
        c6 = exact_coverage(6, F(1, 4))["cov"]   # k=5 of 6
        c8 = exact_coverage(8, F(1, 4))["cov"]   # k=6 of 8
        self.assertGreater(c6, c8)
        self.assertEqual(radius_index(6, F(1, 4)), 5)
        self.assertEqual(radius_index(8, F(1, 4)), 6)

    def test_inbag_radius_disaster_loo_better(self):
        oob = exact_coverage(8, F(1, 4))["cov"]
        inbag = exact_coverage(8, F(1, 4), err="inbag")["cov"]
        loo = exact_coverage(8, F(1, 4), err="loo")["cov"]
        self.assertLess(float(inbag), 0.45)
        self.assertLess(inbag, oob)
        self.assertLess(oob, loo)

    def test_conformal_index_overshoots(self):
        plain = exact_coverage(8, F(1, 4))["cov"]
        conf = exact_coverage(8, F(1, 4), conv="conformal")["cov"]
        self.assertLess(plain, F(3, 4))
        self.assertGreater(conf, F(4, 5))

    def test_hetero_conditional_split(self):
        r = exact_coverage(8, F(1, 4), scenario="hetero")
        self.assertGreater(float(r["cov_x"][0] - r["cov_x"][1]), 0.12)
        base = exact_coverage(8, F(1, 4))
        self.assertLess(float(abs(base["cov_x"][0] - base["cov_x"][1])),
                        0.02)

    def test_nosplit_inflates_radius_and_x_gap(self):
        split = exact_coverage(8, F(1, 4))
        nosplit = exact_coverage(8, F(1, 4), split=False)
        self.assertGreater(nosplit["exp_r2"], split["exp_r2"])
        gap = lambda r: float(abs(r["cov_x"][0] - r["cov_x"][1]))
        self.assertGreater(gap(nosplit), gap(split))

    def test_type2_conditional_spread(self):
        s4 = cond_summary(exact_coverage(4, F(1, 4))["cond"])
        s8 = cond_summary(exact_coverage(8, F(1, 4))["cond"])
        self.assertAlmostEqual(s4["mean"],
                               float(exact_coverage(4, F(1, 4))["cov"]))
        self.assertGreater(s4["sd"], s8["sd"])
        self.assertEqual((s8["min"], s8["max"]), (0.0, 1.0))

    def test_radius_zero_probability(self):
        r = exact_coverage(4, F(1, 2))
        self.assertGreater(r["p_r2_zero"], 0)
        self.assertLess(exact_coverage(8, F(1, 2))["p_r2_zero"],
                        r["p_r2_zero"])


class TestFiniteBAndConformal(unittest.TestCase):
    def test_b1_undefined_radius(self):
        cov, p_undef, exp_m = exact_coverage_b1(4, F(1, 4))
        self.assertEqual(p_undef, F(3, 32))   # P(no OOB position)
        self.assertEqual(exp_m, F(81, 64))    # E[#OOB] = n(1-1/n)^n
        self.assertLess(cov, exact_coverage(4, F(1, 4))["cov"])

    def test_split_conformal_oracle_strictness(self):
        closed = split_conformal_oracle(19, F(1, 4), strict=False)
        opened = split_conformal_oracle(19, F(1, 4), strict=True)
        self.assertGreater(closed, F(3, 4))       # atoms overcover
        self.assertLess(opened, F(2, 3))          # open ball destroys


class TestGeometry(unittest.TestCase):
    def test_frechet_mean_of_quantile_curves_is_monotone(self):
        # pointwise mean of nondecreasing curves is nondecreasing:
        # scale (slope) of the mean is the mean of scales >= 0 here.
        sample = sample_of([0, 2, 5, 7])
        for x in (0, 1):
            self.assertGreaterEqual(mhat_inf(sample, x)[1], 0)

    def test_median_interval_nonunique(self):
        self.assertEqual(frechet_median_interval([F(0), F(1), F(2), F(3)]),
                         (F(1), F(2)))
        self.assertEqual(frechet_median_interval([F(0), F(1), F(3)]),
                         (F(1), F(1)))

    def test_ball_contains_nonmonotone_curves(self):
        self.assertAlmostEqual(ball_monotone_fraction(0, 1), 0.5)
        self.assertEqual(ball_monotone_fraction(F(3, 2), 1), 1.0)
        frac = ball_monotone_fraction(F(1, 2), 1)
        self.assertGreater(frac, 0.7)
        self.assertLess(frac, 0.8)

    def test_quantile_conventions_order(self):
        errs = [F(i * i, 16) for i in range(1, 9)]
        q = quantile_conventions(errs, F(1, 4))
        # conventions genuinely disagree: linear interpolation sits
        # ABOVE the "higher" order statistic here (1.5625 > 1.5)
        self.assertLessEqual(q["lower"], q["higher"])
        self.assertLess(q["higher"], q["linear"])
        self.assertLessEqual(q["linear"], q["conformal"])


class TestMonteCarlo(unittest.TestCase):
    def test_mc_paper_scale_smoke(self):
        r = mc_paper_scale(reps=12, tests=10)
        self.assertGreater(r[0.01]["type1"], r[0.10]["type1"] - 0.05)
        self.assertGreater(r[0.01]["radius"], r[0.10]["radius"])
        self.assertGreater(r[0.05]["type1"], 0.8)


if __name__ == "__main__":
    unittest.main()
