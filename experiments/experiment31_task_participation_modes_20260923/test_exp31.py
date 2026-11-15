import numpy as np

from run_exp31 import (
    DESIGN, derive_task_basis, geometric_basis, jacobian, load_teachers,
    measurement, normalized_basis, rebuild_with_basis,
)


def test_bases_are_scaled_and_physical():
    teachers=load_teachers(); task,_=derive_task_basis(teachers,[0])
    for basis in (geometric_basis(teachers[0]),task):
        assert basis.shape==(16,3)
        assert np.allclose(np.sqrt(np.mean(basis*basis,axis=0)),1.0)
        c,l=rebuild_with_basis(teachers[0],np.zeros(7),basis)
        assert np.allclose(c,teachers[0]["C"])
        assert np.allclose(l,teachers[0]["L"],rtol=1e-9,atol=1e-14)
        assert np.linalg.eigvalsh(c).min()>0 and np.linalg.eigvalsh(l).min()>0


def test_measurement_and_jacobian_are_finite():
    t=load_teachers()[0]; basis=geometric_basis(t)
    f,s=measurement(t,np.zeros(7),basis); j,s2=jacobian(t,basis)
    assert np.allclose(f,0); assert f.shape==s.shape
    assert j.shape==(len(f),7); assert np.isfinite(j).all(); assert np.all(s2>0)

