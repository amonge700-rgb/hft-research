import sys
from pathlib import Path
import numpy as np

ROOT=Path(__file__).resolve().parent
sys.path.insert(0,str(ROOT))
import run_exp32 as e

def test_bridge_and_legacy_spectrum():
    v=e.bridge_phasors(1.0,20.0,50e-9)
    assert v.shape==(len(e.H),2)
    a=e.legacy_pulse_audit()
    assert len(a)==3
    assert a[-1]["relative_amplitude"] < 1e-3

def test_single_direct_jacobian_is_finite():
    t=e.load_teachers()[10]
    j=e.jacobian(lambda z:e.direct_feature(t,z,50e-9,[e.WINDOWS[0]]))
    assert j.shape[1]==3 and np.isfinite(j).all()
    assert np.linalg.matrix_rank(j)==3

if __name__=="__main__":
    test_bridge_and_legacy_spectrum(); test_single_direct_jacobian_is_finite(); print("EXP-032 tests passed")

