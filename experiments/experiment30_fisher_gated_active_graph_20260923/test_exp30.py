import numpy as np

from run_exp30 import (
    MODE_NAMES,
    audit_designs,
    conditional_matrix,
    feasible_designs,
    feature_and_sigma,
    fisher_metrics,
    jacobian,
    load_teachers,
    project_ww_update,
)


def test_design_contract_and_features():
    teachers = load_teachers()
    designs = feasible_designs()
    assert designs[0] == tuple()
    assert all(len(d) <= 2 for d in designs)
    for design in (tuple(), ("tap_P3",), ("tap_P3", "ground_secondary")):
        f, sigma = feature_and_sigma(teachers[0], np.zeros(len(MODE_NAMES)), design)
        assert np.allclose(f, 0.0)
        assert f.shape == sigma.shape
        assert np.all(sigma > 0)
        j, sigma2 = jacobian(teachers[0], design)
        assert j.shape == (len(f), len(MODE_NAMES))
        assert np.isfinite(j).all()
        assert np.allclose(sigma, sigma2)


def test_conditional_fisher_and_gate_are_physical():
    teacher = load_teachers()[0]
    j, _ = jacobian(teacher, ("tap_P3", "ground_secondary"))
    cond = conditional_matrix(j)
    assert np.allclose(cond, cond.T)
    assert np.linalg.eigvalsh(cond).min() > -1e-6
    metrics = fisher_metrics(j)
    assert 0 <= metrics["practical_rank"] <= 3
    dz, rank = project_ww_update(j, np.ones(len(MODE_NAMES)))
    assert np.isfinite(dz).all()
    assert rank == metrics["practical_rank"]
    if rank == 0:
        assert np.allclose(dz[:3], 0.0)


def test_robust_audit_keeps_graphs_separate():
    frame = audit_designs(load_teachers(), [0, 1])
    summaries = frame[frame.record == "robust_summary"]
    assert len(summaries) == len(feasible_designs())
    assert set(frame[frame.record == "per_graph"].graph) == {0, 1}
