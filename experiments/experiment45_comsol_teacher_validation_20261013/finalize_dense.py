"""Publish only a complete, passing dense family; retain intermediate evidence."""
from pathlib import Path
import hashlib
import json
import numpy as np

root = Path(__file__).resolve().parent
out = root / 'results'
expected = ['open_baseline'] + [k + '_' + s for k in
    ['P2_z', 'S2_r', 'reference_gap'] for s in ['minus', 'plus']]
summary = json.loads((out / 'dense_static_summary.json').read_text())
data = np.load(out / 'verified_dense_static_teachers.npz')
assert data['labels'].tolist() == expected, 'Incomplete teacher family'
assert [r['label'] for r in summary['records']] == expected
assert data['C'].shape == data['L'].shape == (7, 8, 8)
teachers = []
for n, label in enumerate(expected):
    c, l = data['C'][n], data['L'][n]
    assert np.isfinite(c).all() and np.isfinite(l).all()
    assert np.linalg.eigvalsh((c+c.T)/2).min() > 0
    assert np.linalg.eigvalsh((l+l.T)/2).min() > 0
    assert np.linalg.norm(c-c.T)/np.linalg.norm(c) < 1e-6
    assert np.linalg.norm(l-l.T)/np.linalg.norm(l) < 1e-6
    assert np.max(c - np.diag(np.diag(c))) < 1e-18
    rec = summary['records'][n]
    assert rec['C']['pass_important'] and rec['L']['pass_important']
    meta = json.loads((out / (label+'_dense2p5') / 'metadata.json').read_text())
    assert max(max(x.values()) for x in meta['checks']) < 1e-6
    model = root / 'models' / (label+'_dense2p5.mph')
    teachers.append(dict(label=label, model=str(model),
        model_sha256=hashlib.sha256(model.read_bytes()).hexdigest(),
        binding=meta['binding'], energy_checks=meta['checks'],
        dense_mesh_comparison=rec))
source = root.parent / 'experiment20_comsol_turn_matrix_teacher_20260915/model/revisions/exp20_teacher_4p4_axisym_C_LM_converged_terminal_verified.mph'
source_hash = hashlib.sha256(source.read_bytes()).hexdigest()
assert source_hash == 'cc5a8e590bac55cb4b9865eccb2244481a3271f9521d0ac0448f257c4c95dd8f'
manifest = dict(status='complete_numerical_static_family', complete=True,
    teacher_count=7, source_model_unchanged=True, source_sha256=source_hash,
    scope='2D axisymmetric 4+4 rectangular turns; uniform epsilon_r=3.5; linear mu_r=2000 core; core V=0; enlarged open outer domain; magnetostatic uniform turn current',
    frequency_scope='Baseline only: 0.1, 1, 10 MHz, primary voltage drive and shorted secondary. Separate field Z and midpoint C mapping required.',
    not_validated=['real hardware/material correspondence', '3D leads and closed-core geometry', 'nonlinear/frequency-dependent core material', 'continuous frequency band to 80 MHz', 'frequency field anchors for six perturbations'],
    teachers=teachers)
(out / 'verified_dense_manifest.json').write_text(json.dumps(manifest, indent=2), encoding='utf-8')
summary.update(complete=True, teacher_count=7, accepted=True)
(out / 'dense_static_summary.json').write_text(json.dumps(summary, indent=2), encoding='utf-8')
old_path = out / 'verified_static_manifest.json'
old = json.loads(old_path.read_text())
old.update(status='intermediate_superseded', superseded_by='verified_dense_manifest.json',
    reason='Ordinary fine mesh failed subsequent local-dense C comparison; retain for audit, not new training.')
old_path.write_text(json.dumps(old, indent=2), encoding='utf-8')
print(json.dumps(dict(teacher_count=7, max_C_important=max(r['C']['maximum_important_mutual'] for r in summary['records']),
    max_L_important=max(r['L']['maximum_important_mutual'] for r in summary['records']),
    source_model_unchanged=True), indent=2))
