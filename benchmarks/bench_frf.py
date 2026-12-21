"""15 tables for frf-lab.  Exact Fraction unless labelled MC (seeded)."""

import math
import sys
import time
from fractions import Fraction as F
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from frf_lab.core import (  # noqa: E402
    ball_monotone_fraction, cond_summary, exact_coverage,
    exact_coverage_b1, leaf_empty_prob, mc_paper_scale, mhat_inf,
    oracle_coverage, prob_no_oob_tree, prob_oob,
    quantile_conventions, radial_dist, radius_index,
    split_conformal_oracle, tree_pred_var, types,
)


def show(title):
    print(f"\n== {title} ==")


def main():
    t0 = time.time()

    show("1. Radial error law d2(Y,m(X)): independent of X (c.2.2) base, "
         "not hetero")
    for sc in ("base", "hetero", "loc_only", "scale_only", "corr",
               "symmetric"):
        print(sc, "x=0", {str(k): str(v) for k, v in
                          radial_dist(sc, 0).items()},
              "x=1", {str(k): str(v) for k, v in
                      radial_dist(sc, 1).items()})

    show("2. Oracle ball (true centre): open '<' (eq.4) vs closed '<='")
    for a in (F(1, 2), F(1, 4), F(1, 10), F(1, 20)):
        r2, cov_open = oracle_coverage(a)
        _, cov_closed = oracle_coverage(a, strict=False)
        print(f"alpha={a} R2={r2} cov_open={cov_open} "
              f"({float(cov_open):.3f}) cov_closed={cov_closed} "
              f"({float(cov_closed):.3f}) nominal={float(1-a):.2f}")

    show("3. Exact Type I/III coverage, infinite forest, by n and alpha")
    for n in (2, 4, 6, 8, 10):
        for a in (F(1, 2), F(1, 4), F(1, 10)):
            r = exact_coverage(n, a)
            print(f"n={n} alpha={a} k={radius_index(n, a)}/{n} "
                  f"cov={float(r['cov']):.4f} x0={float(r['cov_x'][0]):.4f} "
                  f"x1={float(r['cov_x'][1]):.4f} "
                  f"E[R2]={float(r['exp_r2']):.4f} "
                  f"P(R=0)={float(r['p_r2_zero']):.4f}")

    show("4. Type II/IV: conditional coverage spread (alpha=1/4)")
    for n in (4, 8):
        r = exact_coverage(n, F(1, 4))
        s = cond_summary(r["cond"])
        s0 = cond_summary(r["cond_x"][0])
        print(f"n={n} TypeII mean={s['mean']:.3f} sd={s['sd']:.3f} "
              f"q05={s['q05']:.3f} q50={s['q50']:.3f} q95={s['q95']:.3f} "
              f"range=[{s['min']:.2f},{s['max']:.2f}] "
              f"TypeIV(x=0) sd={s0['sd']:.3f}")

    show("5. Radius conventions at n=8, alpha=1/4 (exact coverage)")
    for kw in (dict(), dict(strict=False), dict(conv="lower"),
               dict(conv="conformal")):
        r = exact_coverage(8, F(1, 4), **kw)
        print(kw or "higher+open", f"cov={float(r['cov']):.4f}",
              f"E[R2]={float(r['exp_r2']):.4f}")
    errs = [F(i * i, 16) for i in range(1, 9)]
    print("quantile conventions on a fixed error list:",
          {k: round(v, 4) for k, v in
           quantile_conventions(errs, F(1, 4)).items()})

    show("6. Which errors calibrate the radius? OOB vs in-bag vs LOO "
         "(n=8, alpha=1/4)")
    for err in ("oob", "inbag", "loo"):
        r = exact_coverage(8, F(1, 4), err=err)
        print(err, f"cov={float(r['cov']):.4f}",
              f"E[R2]={float(r['exp_r2']):.4f}")

    show("7. No-split forest: pooled coverage hides the x-gap (alpha=1/4)")
    for n in (4, 8):
        for split in (True, False):
            r = exact_coverage(n, F(1, 4), split=split)
            print(f"n={n} split={split} cov={float(r['cov']):.4f} "
                  f"x0={float(r['cov_x'][0]):.4f} "
                  f"x1={float(r['cov_x'][1]):.4f} "
                  f"E[R2]={float(r['exp_r2']):.4f}")

    show("8. Heteroscedastic radial error (c.2.2 violated): pooled ok, "
         "conditional split")
    for n in (4, 8):
        for a in (F(1, 4), F(1, 10)):
            r = exact_coverage(n, a, scenario="hetero")
            print(f"n={n} alpha={a} cov={float(r['cov']):.4f} "
                  f"x0={float(r['cov_x'][0]):.4f} "
                  f"x1={float(r['cov_x'][1]):.4f}")

    show("9. Scenario sweep (n=8, alpha=1/4)")
    for sc in ("base", "loc_only", "scale_only", "corr", "symmetric",
               "hetero"):
        r = exact_coverage(8, F(1, 4), scenario=sc)
        print(sc, f"cov={float(r['cov']):.4f}",
              f"E[R2]={float(r['exp_r2']):.4f}")

    show("10. Finite B: single tree exact; P(no OOB tree) by n, B")
    for n in (2, 4):
        cov, p_undef, exp_m = exact_coverage_b1(n, F(1, 4))
        print(f"B=1 n={n} cov={float(cov):.4f} "
              f"P(radius undefined)={p_undef} E[#OOB]={exp_m}")
    for n in (4, 10, 400):
        print(f"n={n} P(OOB)={float(prob_oob(n)):.4f} "
              f"P(no OOB tree|B=10)={float(prob_no_oob_tree(n, 10)):.2e} "
              f"B=200: {float(prob_no_oob_tree(n, 200)):.2e}")

    show("11. Empty-leaf fallback = shrinkage of the infinite forest")
    for n, l in ((4, 1), (4, 2), (8, 2), (8, 4), (400, 200)):
        print(f"n={n} leaf={l} p0=P(leaf empty in bootstrap)="
              f"{float(leaf_empty_prob(n, l)):.5f}")
    ty = types()
    sample = [ty[i] for i in (0, 3, 5, 6)]
    print("example sample mhat_inf(0)=", mhat_inf(sample, 0),
          "mhat_inf(1)=", mhat_inf(sample, 1))
    print("one-tree pred var at x=0 (finite-B var = this/B):",
          tree_pred_var(sample, 0), float(tree_pred_var(sample, 0)))

    show("12. Split-conformal oracle centre: calibration alone, "
         "open vs closed")
    for m in (3, 7, 19, 39):
        print(f"m={m} alpha=1/4 closed="
              f"{float(split_conformal_oracle(m, F(1, 4))):.4f} open="
              f"{float(split_conformal_oracle(m, F(1, 4), strict=True)):.4f} "
              f"alpha=1/10 closed="
              f"{float(split_conformal_oracle(m, F(1, 10))):.4f}")

    show("13. Geometry: how much of the ball is still a quantile curve?")
    for cs, r in ((F(1, 2), F(1, 2)), (F(1, 2), F(1)), (F(3, 2), F(1)),
                  (F(0), F(1)), (F(1, 2), F(2))):
        print(f"centre scale={cs} R={r} monotone fraction="
              f"{ball_monotone_fraction(cs, r):.3f}")

    show("14. MC paper scale (n=400, B=200, 8 bins, 100 reps x 25 tests, "
         "seed 20261221) vs paper Type I 0.992/0.946/0.910")
    res = mc_paper_scale(reps=100)
    for a, v in res.items():
        print(f"alpha={a} TypeI={v['type1']:.3f} "
              f"TypeIII x=0/0.5/1={[round(x, 3) for x in v['type3']]} "
              f"mean R={v['radius']:.3f}")

    show("15. MC hetero scale noise x>0.5 doubled: pooled nominal, "
         "Type III split")
    res = mc_paper_scale(reps=100, hetero=True)
    for a, v in res.items():
        print(f"alpha={a} TypeI={v['type1']:.3f} "
              f"TypeIII x=0/0.5/1={[round(x, 3) for x in v['type3']]} "
              f"mean R={v['radius']:.3f}")

    print(f"\n[{time.time() - t0:.1f}s]")


if __name__ == "__main__":
    main()
