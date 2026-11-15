"""Audit saved field anchors; no new solver runs or continuous-band claims."""
from pathlib import Path
import json
import numpy as np

out = Path(__file__).resolve().parent / 'results'
def read(name):
    return json.loads((out / name).read_text())
def complex_value(pair):
    return complex(*pair)
coarse = read('rlc_anchor_mesh5p0.json')
fine = read('rlc_anchor_mesh2p5.json')
mesh_records = []
for a, b in zip(coarse, fine):
    assert a['frequency'] == b['frequency']
    groups = {
        'end_current': ['mef.ICoil_1', 'mef.ICoil_2'],
        'turn_potential': ['mean'+w+str(i)+'(V)' for w in ['P','S'] for i in range(1,5)]}
    rec = {'frequency_Hz': a['frequency']}
    for group, keys in groups.items():
        x = np.array([complex_value(a['values'][k]) for k in keys])
        y = np.array([complex_value(b['values'][k]) for k in keys])
        error = float(np.linalg.norm(x-y)/np.linalg.norm(y))
        assert error < .01
        rec[group+'_relative_change'] = error
    mesh_records.append(rec)
comparison = read('rlc_comparison.json')['records']
chosen = [r for r in comparison if r['method'] == 'midpoint_field_Z']
assert len(chosen) == 3, [r['method'] for r in comparison]
assert [r['frequency_Hz'] for r in chosen] == [100000,1000000,10000000]
for r in chosen:
    assert max(r['four_modal_relative_errors']) < .01
    assert r['potential_relative_error'] < .01
    assert r['net_displacement_relative_error'] < .01
for r in read('frequency_z_summary.json'):
    assert r['reciprocity_error'] < 1e-6
    assert r['minimum_real_eigenvalue_ohm'] > 0
domain = read('frequency_domain_check.json')
assert domain['current_relative_change'] < .01 and domain['potential_relative_change'] < .01
receipt = dict(status='passed_declared_baseline_anchors_only',
    frequency_Hz=[100000,1000000,10000000], excitation='primary 1 V; secondary short; coil starts 0 V',
    mesh_records=mesh_records, field_circuit_records=chosen,
    domain_check=domain,
    exclusions=['continuous band', 'six perturbed frequency models', 'real material/hardware', 'independent solver replication'])
(out / 'verified_frequency_receipt.json').write_text(json.dumps(receipt, indent=2), encoding='utf-8')
print(json.dumps(mesh_records, indent=2))
