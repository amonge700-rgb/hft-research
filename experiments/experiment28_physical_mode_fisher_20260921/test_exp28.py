import numpy as np

from run_exp28 import MODE_NAMES, jacobian, load_teachers, rebuild_physical


def test_physical_rebuild_and_jacobian():
    teacher = load_teachers()[0]
    c, l = rebuild_physical(teacher, np.zeros(len(MODE_NAMES)))
    assert np.allclose(c, teacher["C"])
    assert np.allclose(l, teacher["L"], rtol=1e-10, atol=1e-14)
    assert np.allclose(c, c.T)
    assert np.allclose(l, l.T)
    assert np.linalg.eigvalsh(c).min() > 0
    assert np.linalg.eigvalsh(l).min() > 0
    j = jacobian(teacher)
    assert j.shape[1] == len(MODE_NAMES)
    assert np.isfinite(j).all()
    assert (np.linalg.norm(j, axis=0) > 0).all()
