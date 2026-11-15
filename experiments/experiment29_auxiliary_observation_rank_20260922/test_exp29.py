import numpy as np

from run_exp29 import (
    MODE_NAMES,
    all_designs,
    conditional_ww_fisher,
    feature,
    jacobian,
    load_teachers,
    metrics,
)


def test_features_and_jacobians_are_finite():
    teacher = load_teachers()[0]
    zero = np.zeros(len(MODE_NAMES))
    for design in all_designs():
        f = feature(teacher, zero, design)
        j = jacobian(teacher, design)
        assert np.allclose(f, 0.0)
        assert j.shape[1] == len(MODE_NAMES)
        assert np.isfinite(j).all()
        assert (np.linalg.norm(j, axis=0) > 0).all()


def test_derived_two_port_channels_do_not_add_local_row_rank():
    teacher = load_teachers()[0]
    jb = jacobian(teacher, "base")
    for design in ("base_plus_common", "base_plus_asymmetric"):
        jd = jacobian(teacher, design)
        assert np.linalg.matrix_rank(jd, tol=1e-7) <= np.linalg.matrix_rank(jb, tol=1e-7)


def test_metrics_and_conditional_fisher_are_physical():
    teacher = load_teachers()[0]
    j = jacobian(teacher, "base_plus_tap_P3")
    row, eig = metrics(j)
    assert np.allclose(eig, conditional_ww_fisher(j))
    assert np.all(eig >= 0)
    assert 0 <= row["ww_conditional_effective_rank"] <= 3
    assert 0 <= row["ww_practical_rank_at_10pct_std"] <= 3
    assert np.isfinite(row["ww_weakest_crlb_std"])
    assert 0 <= row["overall_effective_rank"] <= len(MODE_NAMES)
    assert 0 <= row["ww_max_abs_correlation"] <= 1 + 1e-10
