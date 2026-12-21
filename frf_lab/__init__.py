"""frf-lab: exact finite analogue of OOB prediction regions for
functional-valued random forests (arXiv:2612.28190)."""

from .core import (  # noqa: F401
    KAPPA, ball_monotone_fraction, compositions, cond_summary, d2,
    exact_coverage, exact_coverage_b1, frechet_median_interval,
    leaf_empty_prob, loo_pred, m_true, mc_paper_scale,
    multinomial_weight, mhat_inf, oob_inf, oracle_coverage,
    prob_no_oob_tree, prob_oob, quantile_conventions, radial_dist,
    radius_index, split_conformal_oracle, tree_pred, tree_pred_var,
    types,
)

__version__ = "0.1.0"
