"""Score the prespecified +10% TPS bus condition with frozen TPS coefficients."""
import json
from pathlib import Path

import numpy as np

from analyze_matched import forward, gate_check, load_record, score
from analysis_support import matrices
from run import modal_h

HERE = Path(__file__).resolve().parent
source = json.loads((HERE / "results.json").read_text(encoding="utf-8"))
assert source["numerical_gate_pass"]
train = load_record("tps")
assert train["sha256"] == source["operating"]["tps"]["sha256"]
new = load_record("tps_bus110")
gates = {b: gate_check("tps_bus110", b) for b in ("p", "s")}
gate_pass = all(q["both_on_samples"] == 0 and
                all(.005 < f < .05 for f in q["both_off_fraction_by_leg"])
                for q in gates.values())
numerical_gate_pass = bool(gate_pass and new["drift"] <= .05 and new["power_W"] > 0)

l,r,c_raw,a = matrices()
c = c_raw + 1e-14*np.eye(58)
gnode = np.diag(c.sum(axis=1))
h = modal_h(l,a)
gport = h.T @ gnode @ h
base, design = forward(new["v"],new["dt"],l,r,c,a,gport)
frozen_z = np.asarray(source["fits"]["tps"]["z_pF"])
pred = base + np.einsum("hij,j->hi",design,frozen_z)
observed = new["i"]
result = {
    "source_training_sha256": train["sha256"],
    "holdout_sha256": new["sha256"],
    "frozen_z_pF": frozen_z.tolist(),
    "refit": False,
    "frequency_band_Hz": [100000,2000000],
    "numerical_gate_pass": numerical_gate_pass,
    "device_stress_and_ZVS_verified": False,
    "gate_pass": gate_pass,
    "gates": gates,
    "holdout_drift": new["drift"],
    "holdout_primary_power_W": new["power_W"],
    "holdout_secondary_power_W": new["secondary_power_W"],
    "holdout_terminal_power_balance_W": new["terminal_power_balance_W"],
    "voltage_spectrum_change_h1_20": float(np.linalg.norm(new["v"][1:21]-train["v"][1:21])
                                            /np.linalg.norm(train["v"][1:21])),
    "frozen_score_h1_20": score(observed,pred),
    "four_current_absolute_error_A": float(np.linalg.norm(observed[:20]-pred[:20])),
    "four_current_relative_error": float(np.linalg.norm(observed[:20]-pred[:20])
                                          /np.linalg.norm(observed[:20])),
    "caveat": "Frozen conditional four-terminal-voltage-driven prediction; oracle magnetic/ground background; one numerical run, no hardware or uncertainty interval."
}
(HERE / "holdout_results.json").write_text(json.dumps(result,indent=2),encoding="utf-8")
print(json.dumps(result,indent=2))
