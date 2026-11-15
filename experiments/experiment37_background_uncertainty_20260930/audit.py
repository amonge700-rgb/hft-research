"""Recompute reported validation statistics and check frozen estimator hashes."""
from pathlib import Path
import csv,json,hashlib
import numpy as np
ROOT=Path(__file__).resolve().parent
checks={}
for folder in ['results','results_joint_background','results_validation']:
    rows=list(csv.DictReader((ROOT/folder/'trials.csv').open(encoding='utf-8-sig')))
    assert len(rows)==1920
    checks[folder+'_rows']=len(rows)
rows=list(csv.DictReader((ROOT/'results_validation/trials.csv').open(encoding='utf-8-sig')))
summary=json.loads((ROOT/'results_validation/summary.json').read_text())
for s in summary['summaries']:
    rr=[r for r in rows if r['case']==s['case'] and r['method']==s['method']]
    assert len(rr)==240
    for key in ['Cx_error_pct','Cd1_error_pct','Cd2_error_pct','held_cap_error_pct']:
        assert np.isclose(np.percentile([float(r[key]) for r in rr],95),s[key+'_p95'])
    bad=sum(r['accepted']=='True' and max(float(r[k]) for k in ['Cx_error_pct','Cd1_error_pct','Cd2_error_pct'])>10 for r in rr)
    assert bad==s['false_accept_count']
for name,digest in json.loads((ROOT/'results_validation/frozen_code_hashes.json').read_text()).items():
    assert hashlib.sha256((ROOT/name).read_bytes()).hexdigest()==digest
checks['frozen_code_hashes_match']=True
checks['validation_statistics_match_csv']=True
checks['magnetic_reduction_max_error_A']=summary['mag2_max_absolute_error_A']
(ROOT/'AUDIT.json').write_text(json.dumps(checks,indent=2))
print(json.dumps(checks,indent=2))
